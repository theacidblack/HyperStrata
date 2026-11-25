# HyperStrata lab - model editor.

$script:Fields = @(
    @{ k = "gguf";         g = "MODEL";    label = "GGUF file" },
    @{ k = "family";       g = "";         label = "family" },
    @{ k = "vision";       g = "";         label = "vision" },
    @{ k = "mmproj";       g = "";         label = "mmproj file" },
    @{ k = "ctx";          g = "CONTEXT";  label = "context" },
    @{ k = "threads";      g = "";         label = "threads" },
    @{ k = "batch";        g = "";         label = "prompt batch" },
    @{ k = "window";       g = "";         label = "window" },
    @{ k = "tail_skip";    g = "";         label = "tail skip" },
    @{ k = "swaps";        g = "";         label = "expert swaps" },
    @{ k = "kv";           g = "";         label = "KV cache" },
    @{ k = "temp";         g = "SAMPLING"; label = "temperature" },
    @{ k = "top_p";        g = "";         label = "top_p" },
    @{ k = "top_k";        g = "";         label = "top_k" },
    @{ k = "min_p";        g = "";         label = "min_p" },
    @{ k = "presence";     g = "";         label = "presence" },
    @{ k = "extra";        g = "ADVANCED"; label = "extra flags" },
    @{ k = "ram_experts";  g = "";         label = "RAM experts (-1 = all)" },
    @{ k = "vram_reserve"; g = "";         label = "VRAM reserve MiB" },
    @{ k = "port";         g = "";         label = "port" }
)

function Get-FieldValue($m, $key) {
    if ($key -eq "vision") { if ($m.vision) { return "on" } else { return "off" } }
    if ($key -eq "kv") { return "q4_0 (locked)" }
    $v = "$($m.$key)"
    if ([string]::IsNullOrWhiteSpace($v)) { return "-" }
    return $v
}

function Screen-Editor($lay) {
    if (-not $script:Cat) { Reload-Catalog }
    $all = @($script:Cat.models)
    if ($script:EditIndex -lt 0 -or $script:EditIndex -ge $all.Count) {
        $script:Mode = "tab"; $script:Tab = "Models"
        return @{ Body = @("Model is gone."); Hint = ""; Title = "Editor" }
    }
    $m = $all[$script:EditIndex]
    if ($script:Field -lt 0) { $script:Field = 0 }
    if ($script:Field -ge $script:Fields.Count) { $script:Field = $script:Fields.Count - 1 }

    $rows = @()
    $fi = 0
    foreach ($f in $script:Fields) {
        if ($f.g) { $rows += @{ T = "g"; Text = $f.g } }
        $rows += @{ T = "f"; I = $fi; F = $f }
        $fi++
    }
    $selRow = 0
    for ($r = 0; $r -lt $rows.Count; $r++) {
        if ($rows[$r].T -eq "f" -and $rows[$r].I -eq $script:Field) { $selRow = $r; break }
    }
    $viewRows = $lay.Body - 4
    if ($viewRows -lt 3) { $viewRows = 3 }
    $start = 0
    if ($selRow -ge $viewRows) { $start = $selRow - $viewRows + 1 }
    if ($start -gt ($rows.Count - $viewRows)) { $start = [Math]::Max(0, $rows.Count - $viewRows) }

    $body = New-Object System.Collections.ArrayList
    [void]$body.Add("  " + (C $script:Text "$($m.title)") + (Mute ("   " + $m.family + " / " + $m.arch)))
    [void]$body.Add("  " + (Mute ("from " + $m.source)))
    [void]$body.Add("")
    $labelW = 24
    $maxV = [Math]::Max(8, $lay.Inner - $labelW - 8)
    for ($r = $start; $r -lt $rows.Count -and $body.Count -lt ($lay.Body - 1); $r++) {
        $row = $rows[$r]
        if ($row.T -eq "g") {
            [void]$body.Add("  " + (CB $script:Text $row.Text))
            continue
        }
        $f = $row.F
        $val = Get-FieldValue $m $f.k
        if ($val.Length -gt $maxV) { $val = $val.Substring(0, [Math]::Max(1, $maxV - 3)) + "..." }
        if ($row.I -eq $script:Field) {
            $plain = "  > " + $f.label.PadRight($labelW) + "  " + $val
            [void]$body.Add((Row-Sel $plain $lay.Inner))
        } else {
            [void]$body.Add("    " + (C $script:Muted $f.label.PadRight($labelW)) + "  " + (C $script:Text $val))
        }
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Hints @(@("w/s", "field"), @("enter", "edit"), @("p", "file"), @("v", "vision"), @("r", "run"), @("c", "copy"), @("del", "remove"), @("esc", "back")))
    return @{ Body = @($body); Hint = $hint; Title = "Edit " + $m.title }
}

function Edit-CurrentField {
    if (-not $script:Cat) { Reload-Catalog }
    $all = @($script:Cat.models)
    if ($script:EditIndex -lt 0 -or $script:EditIndex -ge $all.Count) { return }
    $m = $all[$script:EditIndex]
    $f = $script:Fields[$script:Field]
    $key = $f.k
    if ($key -eq "vision") { $m.vision = -not $m.vision; Save-Catalog $script:Cat; Reload-Catalog; return }
    if ($key -eq "kv") { Toast "KV is q4_0 only"; return }
    if ($key -eq "gguf") {
        $picked = Select-FileDialog "$($m.gguf)" "GGUF model (*.gguf)|*.gguf|All files (*.*)|*.*" "Choose the model file"
        if ($picked) {
            $m.gguf = $picked
            $arch = Read-GgufArch $picked
            if ($arch) { $m.arch = $arch; $fam = Get-FamilyForArch $arch; if ($fam) { $m.family = $fam } }
            $mm = Find-Mmproj $picked
            if ($mm) { $m.mmproj = $mm; $m.vision = $true }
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
            $m.vision = $true
            Save-Catalog $script:Cat
            Reload-Catalog
            Toast ("mmproj: " + (Split-Path -Leaf $picked))
            return
        }
    }
    $val = Get-FieldValue $m $key
    if ($val -eq "-") { $val = "" }
    $script:Edit = @{ Prompt = $f.label; Value = $val; Kind = "field"; Key = $key; Model = $m }
}

function Handle-EditorKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    if (-not $script:Cat) { Reload-Catalog }
    $all = @($script:Cat.models)
    if ($script:EditIndex -lt 0 -or $script:EditIndex -ge $all.Count) { $script:Mode = "tab"; $script:Tab = "Models"; return }
    $m = $all[$script:EditIndex]

    if ($kn -eq "Escape") {
        Save-Catalog $script:Cat
        Reload-Catalog
        $script:Mode = "tab"
        $script:Tab = "Models"
        return
    }
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:Field -gt 0) { $script:Field-- }; return }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:Field -lt $script:Fields.Count - 1) { $script:Field++ }; return }
    if ($kn -eq "Enter" -or $kn -eq "Spacebar") { Edit-CurrentField; return }
    if ($kc -eq "P") { Open-Picker $m "editor" 0; return }
    if ($kc -eq "V") { $m.vision = -not $m.vision; Save-Catalog $script:Cat; Reload-Catalog; return }
    if ($kc -eq "R") {
        $script:Tab = "Dashboard"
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
        $act = {
            Remove-ModelByIndex $idx
            $script:Mode = "tab"
            $script:Tab = "Models"
            Toast ("removed " + $title)
        }.GetNewClosure()
        $script:Confirm = @{ Text = ("remove " + $title + "?"); Yes = $act }
        return
    }
}

function Open-Editor([int]$idx) {
    $script:EditIndex = $idx
    $script:Field = 0
    $script:Mode = "editor"
    $script:Tab = "Models"
}
