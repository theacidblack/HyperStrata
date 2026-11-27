# HyperStrata lab - quick context picker.
#
# One key on Launchers or Models changes the context of the selected launcher.
# The values are the ones this engine and its families are tested with. The
# change is saved at once and applies on the next start, so no reload happens
# under a running model.

$script:CtxValues = @(32768, 65536, 131072, 204800, 262144)
$script:CtxLabels = @("32K", "64K", "128K", "200K", "262K")
$script:CtxBackTab = "Launchers"

function Open-Context([int]$idx) {
    $script:CtxIndex = $idx
    $script:CtxSel = 2
    if ($script:Mode -eq "tab") { $script:CtxBackTab = $script:Tab }
    $all = @($script:Cat.models)
    if ($idx -ge 0 -and $idx -lt $all.Count) {
        $cur = 0
        [void][int]::TryParse("$($all[$idx].ctx)", [ref]$cur)
        for ($i = 0; $i -lt $script:CtxValues.Count; $i++) {
            if ($script:CtxValues[$i] -eq $cur) { $script:CtxSel = $i }
        }
    }
    $script:Mode = "context"
}

# The launcher tuning that a context pick keeps. The page already has the
# launcher; these are its own fields, so the pick is made with the whole setting
# in sight instead of only the token count.
function Get-ContextDetailRows($m, [int]$ctx) {
    $val = {
        param($name)
        if ($m -and $null -ne $m.$name -and "$($m.$name)" -ne "") { return "$($m.$name)" }
        return "-"
    }
    $kv = ""
    if ($m) { $kv = "$($m.kv)" }
    if (-not $kv) { $kv = "q4_0" }
    return @(
        @("context", ("$ctx tokens after Enter")),
        @("KV cache", $kv),
        @("temperature", (& $val "temp")),
        @("top_p", (& $val "top_p")),
        @("top_k", (& $val "top_k")),
        @("min_p", (& $val "min_p")),
        @("presence", (& $val "presence")),
        @("prompt batch", (& $val "batch")),
        @("window", (& $val "window")),
        @("tail skip", (& $val "tail_skip")),
        @("expert swaps", (& $val "swaps")),
        @("threads", (& $val "threads")),
        @("RAM experts", (& $val "ram_experts")),
        @("VRAM reserve", (& $val "vram_reserve"))
    )
}

function Screen-Context($lay) {
    $all = @($script:Cat.models)
    if ($script:CtxIndex -lt 0 -or $script:CtxIndex -ge $all.Count) {
        $script:Mode = "tab"; $script:Tab = "Launchers"
        return @{ Body = @((Pad (C $script:Text "No model is selected.")), (Pad (Mute "Esc goes back to Launchers."))); Hint = ""; Title = "Context" }
    }
    $m = $all[$script:CtxIndex]
    if ($script:CtxSel -lt 0) { $script:CtxSel = 0 }
    if ($script:CtxSel -ge $script:CtxValues.Count) { $script:CtxSel = $script:CtxValues.Count - 1 }
    $body = New-Object System.Collections.ArrayList
    $titleRoom = [Math]::Max(10, (Field-Room $lay.Inner))
    [void]$body.Add((Field "model" (C $script:Text (Trunc-End "$($m.title)" $titleRoom))))
    [void]$body.Add((Field "context" ((C $script:Text "$($m.ctx)") + (Mute " tokens now. Pick one; it saves at once and applies on the next start."))))
    [void]$body.Add("")
    $labelW = $script:LabelW
    for ($i = 0; $i -lt $script:CtxValues.Count; $i++) {
        $v = $script:CtxValues[$i]
        $label = $script:CtxLabels[$i]
        $note = "tokens"
        if ($v -eq 131072) { $note = "tokens, the standard for this engine" }
        if ($v -eq 262144) { $note = "tokens, the most KV memory" }
        if ($v -eq 32768) { $note = "tokens, the smallest KV memory" }
        $isNow = ($v -eq [int]$m.ctx)
        $mark = "  "
        if ($isNow) { $mark = "* " }
        if ($i -eq $script:CtxSel) {
            [void]$body.Add((Row-Sel ("  > " + (PadT $label $labelW) + "$v" + "   " + $note) $lay.Inner))
        } else {
            $line = (C $script:Ok $mark) + (Mute (PadT $label $labelW)) + (C $script:Text "$v") + "   " + (Mute $note)
            [void]$body.Add((( " " * $script:Gutter) + $line))
        }
    }
    [void]$body.Add("")
    # The value block fills the window the list leaves. It is only drawn when
    # there is room for its header and a few rows; a short window keeps the
    # list and the note it always had.
    $cap = $lay.Body - $body.Count - 2
    if ($cap -ge 3) {
        $selV = $script:CtxValues[$script:CtxSel]
        $selL = $script:CtxLabels[$script:CtxSel]
        [void]$body.Add((Section "THIS PICK KEEPS" ("$selL  $selV tokens")))
        $rows = @(Get-ContextDetailRows $m $selV)
        $valRoom = [Math]::Max(4, (Field-Room $lay.Inner))
        for ($d = 0; $d -lt $rows.Count -and $d -lt ($cap - 1); $d++) {
            $r = $rows[$d]
            [void]$body.Add((Field $r[0] (C $script:Text (Trunc-End "$($r[1])" $valRoom))))
        }
        [void]$body.Add("")
    }
    $running = Get-ServerInfoCached
    if ($running.Running -and (Test-RunMatch $m (Get-RunRef $running))) {
        [void]$body.Add((Pad (C $script:Warn "This model is running. The new context applies the next time it starts.")))
    } else {
        [void]$body.Add((Pad (Mute "Press 1-5 to pick, Enter to apply, Esc to cancel.")))
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    $hint = (Get-ScreenHints "Context" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "Context" }
}

function Apply-Context([int]$opt) {
    $all = @($script:Cat.models)
    if ($script:CtxIndex -lt 0 -or $script:CtxIndex -ge $all.Count) { $script:Mode = "tab"; return }
    if ($opt -lt 0 -or $opt -ge $script:CtxValues.Count) { return }
    $m = $all[$script:CtxIndex]
    Set-ModelArgValue $m '--max-context' "$($script:CtxValues[$opt])"
    Save-Catalog $script:Cat
    Reload-Catalog
    $script:Mode = "tab"
    $script:Tab = $script:CtxBackTab
    Toast ("context " + $script:CtxValues[$opt] + " for " + $m.title + "; applies on the next start")
}

function Handle-ContextKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    if ($kn -eq "Escape" -or $kn -eq "Backspace") { $script:Mode = "tab"; $script:Tab = $script:CtxBackTab; return }
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:CtxSel -gt 0) { $script:CtxSel-- }; return }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:CtxSel -lt $script:CtxValues.Count - 1) { $script:CtxSel++ }; return }
    $page = [Math]::Max(1, $script:Lay.Body - 5)
    if ($kn -eq "PageUp") { $script:CtxSel = [Math]::Max(0, $script:CtxSel - $page); return }
    if ($kn -eq "PageDown") { $script:CtxSel = [Math]::Min($script:CtxValues.Count - 1, $script:CtxSel + $page); return }
    if ($kn -eq "Home") { $script:CtxSel = 0; return }
    if ($kn -eq "End") { $script:CtxSel = $script:CtxValues.Count - 1; return }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return }
    if ($kc -match '^[1-5]$') { Apply-Context ([int]$kc - 1); return }
    if ($kn -eq "Enter" -or $kn -eq "Spacebar") { Apply-Context $script:CtxSel; return }
}
