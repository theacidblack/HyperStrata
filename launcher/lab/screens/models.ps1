# HyperStrata lab - Models tab.

function Screen-Models($lay) {
    if (-not $script:Cat) { Reload-Catalog }
    $all = @($script:Cat.models)
    if ($all.Count -eq 0) { $script:ModelSel = 0 }
    elseif ($script:ModelSel -ge $all.Count) { $script:ModelSel = $all.Count - 1 }
    elseif ($script:ModelSel -lt 0) { $script:ModelSel = 0 }
    $ready = Get-ReadyMap
    $body = New-Object System.Collections.ArrayList
    [void]$body.Add("")
    [void]$body.Add("  " + (Mute "Pick a model, then Enter to edit it.  N adds a new one."))
    [void]$body.Add("  " + (Mute "Tuned for 8 GB VRAM and 32 GB RAM. If a model does not fit: K lowers the context first, then use a lower quant, or both."))
    [void]$body.Add("")
    $nw = [Math]::Max(10, $lay.Inner - 30)
    [void]$body.Add("    " + (Mute ("NAME".PadRight($nw) + "  " + "FAMILY".PadRight(9) + "  FILE")))
    if ($all.Count -eq 0) {
        [void]$body.Add("")
        [void]$body.Add("    " + (C $script:Text "No models yet."))
        [void]$body.Add("    " + (Mute "O picks the folder that holds your model files."))
        [void]$body.Add("    " + (Mute "Every runnable file in it appears here, named after the file."))
        [void]$body.Add("    " + (Mute "N makes a launcher by hand. T applies a tuning preset to the one selected."))
    }
    $room = [Math]::Max(1, ($lay.Body - 2) - $body.Count)
    $first = 0
    if ($script:ModelSel -ge $room) { $first = $script:ModelSel - $room + 1 }
    $i = $first
    while ($i -lt $all.Count -and $body.Count -lt ($lay.Body - 2)) {
        $m = $all[$i]
        $ok = [bool]$ready["$($m.id)"]
        $title = "$($m.title)"
        if ($title.Length -gt $nw) { $title = $title.Substring(0, [Math]::Max(1, $nw - 3)) + "..." }
        $file = "no file"
        if ($ok) { $file = "ready" }
        if ($i -eq $script:ModelSel) {
            $plain = "  > " + $title.PadRight($nw) + "  " + "$($m.family)".PadRight(9) + "  " + $file
            [void]$body.Add((Row-Sel $plain $lay.Inner))
        } else {
            $col = $script:Warn
            if ($ok) { $col = $script:Ok }
            [void]$body.Add("    " + (C $script:Text $title.PadRight($nw)) + "  " + (C $script:Muted "$($m.family)".PadRight(9)) + "  " + (C $col $file))
        }
        $i++
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Hints @(@("w/s", "select"), @("enter", "edit"), @("n", "new"), @("t", "preset"), @("p", "file"), @("o", "folder"), @("del", "remove"), @("esc", "back")))
    return @{ Body = @($body); Hint = $hint; Title = "Models" }
}

function Handle-ModelsKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $all = @($script:Cat.models)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:ModelSel -gt 0) { $script:ModelSel--; return $true }; return $false }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { Move-Sel ([ref]$script:ModelSel) 1 $all.Count; return $true }
    if ($kn -eq "Enter") { if ($all.Count -gt 0) { Open-Editor $script:ModelSel }; return $true }
    if ($kc -eq "N") { New-Model; return $true }
    if ($kc -eq "O") { Start-Setup; return $true }
    if ($kc -eq "P" -and $all.Count -gt 0) { Open-Picker $all[$script:ModelSel] "tab" 0; return $true }
    if ($kc -eq "T" -and $all.Count -gt 0) { $script:EditIndex = $script:ModelSel; Open-PresetPicker; return $true }
    if ($kc -eq "K" -and $all.Count -gt 0) {
        $m = $all[$script:ModelSel]
        $now = 0
        [void][int]::TryParse("$($m.ctx)", [ref]$now)
        $next = 32768
        if ($now -gt 65536) { $next = 65536 }
        elseif ($now -gt 32768) { $next = 32768 }
        elseif ($now -gt 16384) { $next = 16384 }
        $m.ctx = $next
        Save-Catalog $script:Cat
        Reload-Catalog
        Toast ("context " + $next + " for " + $m.title + ". If it still does not fit, use a lower quant.")
        return $true
    }
    if ($kn -eq "Delete" -and $all.Count -gt 0) {
        $idx = $script:ModelSel
        $title = $all[$idx].title
        $script:Confirm = @{ Text = ("remove " + $title + "?"); Kind = "remove-model"; Index = $idx; Title = $title }
        return $true
    }
    return $false
}

function New-Model {
    if (-not $script:Cat) { Reload-Catalog }
    $nm = [pscustomobject]@{
        id = "custom-" + (Get-Date -Format "HHmmss"); family = "qwen36"
        name = "custom"; title = "New model"; source = ""
        arch = "qwen35moe"; gguf = ""; mmproj = ""; vision = $false
        ctx = 131072; temp = 0.6; top_p = 0.95; top_k = 20; min_p = 0.0; presence = 0.0
        batch = 2048; window = 8; tail_skip = 6; swaps = 64; threads = 6
        kv = "q4_0"; extra = ""; ram_experts = ""; port = 8080; vram_reserve = 256
    }
    $script:Cat.models += $nm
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
    $script:Cat.models = @($script:Cat.models | Where-Object { $_.id -ne $m.id })
    Save-Catalog $script:Cat
    Reload-Catalog
    $script:ModelSel = [Math]::Max(0, $script:ModelSel - 1)
}
