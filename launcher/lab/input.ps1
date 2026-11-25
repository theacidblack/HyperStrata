# HyperStrata lab - keyboard, overlays and dispatch.

function Get-KeyChar($k) {
    if ($null -eq $k.KeyChar) { return "" }
    $c = [string]$k.KeyChar
    if ($c.Length -eq 0) { return "" }
    if ([int][char]$c -lt 32) { return "" }
    return $c.ToUpperInvariant()
}

function Is-Shift($k) { return (($k.Modifiers -band [ConsoleModifiers]::Shift) -ne 0) }

function Step-Tab([int]$d) {
    $i = [Array]::IndexOf($script:Tabs, $script:Tab)
    if ($i -lt 0) { $i = 0 }
    $i = ($i + $d + $script:Tabs.Count) % $script:Tabs.Count
    $script:Tab = $script:Tabs[$i]
    $script:Focus = "tabs"
    if (-not $script:Cat) { Reload-Catalog }
}

function Move-Sel([ref]$value, [int]$d, [int]$count) {
    if ($count -le 0) { $value.Value = 0; return }
    $v = $value.Value + $d
    if ($v -lt 0) { $v = 0 }
    if ($v -ge $count) { $v = $count - 1 }
    $value.Value = $v
}

function Request-Quit {
    $info = Get-ServerInfoCached
    $what = "leave the lab?"
    if ($info.Running) { $what = "leave the lab? the server and its engine keep the card until you stop them" }
    $script:Confirm = @{ Text = $what; Kind = "quit" }
}

function Request-Stop {
    $info = Get-ServerInfoCached
    if (-not $info.Running) { Toast "nothing is running"; return }
    $port = $info.Port
    $script:Confirm = @{ Text = ("stop the server on port " + $port + " and its engine?"); Kind = "stop"; Port = $port }
}

function Apply-Input($in, [string]$value) {
    $v = $value
    if ($null -eq $v) { $v = "" }
    $v = $v.Trim()
    if ($in.Kind -eq "field") {
        $m = $null
        if ($script:EditIndex -ge 0 -and $script:EditIndex -lt @($script:Cat.models).Count) { $m = @($script:Cat.models)[$script:EditIndex] }
        if (-not $m) { return }
        $key = $in.Key
        if ($key -eq "kv") { $m.kv = "q4_0"; Toast "KV stays q4_0"; return }
        $intKeys = @("ctx", "threads", "batch", "window", "tail_skip", "swaps", "port", "vram_reserve")
        $fltKeys = @("temp", "top_p", "top_k", "min_p", "presence")
        if ($intKeys -contains $key) {
            if ($v -notmatch '^\d+$') { Toast "enter a whole number"; return }
            $m.$key = [int]$v
        } elseif ($fltKeys -contains $key) {
            if ($v -notmatch '^\d+(\.\d+)?$') { Toast "enter a number"; return }
            $m.$key = [double]$v
        } else {
            $m.$key = $v
        }
        Save-Catalog $script:Cat
        Reload-Catalog
        Toast ("set " + $key)
        return
    }
    if ($in.Kind -eq "build") {
        $b = Get-BuildCached
        if ($in.Key -eq "jobs" -and $v -notmatch '^\d+$') { Toast "enter a whole number"; return }
        if ($in.Key -eq "dir") {
            if ($v -notmatch '^build-[A-Za-z0-9._-]+$' -or $v -match '\.\.') { Toast "use a folder name like build-hyper"; return }
        }
        if ($v.Length -eq 0) { return }
        $b.($in.Key) = $v
        Save-BuildConfig $b
        Toast ("set " + $in.Key)
        return
    }
    if ($in.Kind -eq "migrate") {
        if ($v.Length -eq 0) { return }
        Request-Migrate $v
        return
    }
    if ($in.Kind -eq "picker-path") {
        if ($v.Length -eq 0) { return }
        $m = $in.Model
        if ($m) {
            if (-not (Test-Path $v)) { Toast "that path does not exist"; return }
            $m.gguf = $v
            $fam = Get-FamilyGuess (Split-Path -Leaf $v)
            if ($fam) { $m.family = $fam }
            $mm = Find-Mmproj $v
            if ($mm) { $m.mmproj = $mm }
            Save-Catalog $script:Cat
            Reload-Catalog
            Toast "path set"
        }
        $script:Mode = "editor"
        return
    }
    if ($in.Kind -eq "setup-folder") {
        if ($v.Length -eq 0) { return }
        if (-not (Test-Path -LiteralPath $v -PathType Container)) { Toast "that folder does not exist"; return }
        Scan-SetupFolder $v
        return
    }
    if ($in.Kind -eq "setup-path") {
        if ($v.Length -eq 0) { return }
        $m = $in.Model
        if ($m) {
            if (-not (Test-Path -LiteralPath $v)) { Toast "that path does not exist"; return }
            $m.gguf = $v
            $fam = Get-FamilyGuess (Split-Path -Leaf $v)
            if ($fam) { $m.family = $fam }
            $mm = Find-Mmproj $v
            if ($mm) { $m.mmproj = $mm }
            Toast "path set"
        }
        return
    }
    if ($in.Kind -eq "copy") {
        if ($v.Length -eq 0) { return }
        $srcIdx = $script:EditIndex
        if ($srcIdx -lt 0 -or $srcIdx -ge @($script:Cat.models).Count) { return }
        $src = @($script:Cat.models)[$srcIdx]
        $new = $src.PSObject.Copy()
        $new.id = $src.id + "-" + (Get-Date -Format "HHmmss")
        $new.name = $v
        $new.title = $v
        $script:Cat.models += $new
        Save-Catalog $script:Cat
        Reload-Catalog
        $script:EditIndex = @($script:Cat.models).Count - 1
        Toast ("copied to " + $v)
        return
    }
}

function Handle-InputKey($k) {
    $in = $script:Edit
    if (-not $in) { return }
    $kn = $k.Key.ToString()
    # A box that opens with a value replaces it on the first keystroke rather
    # than appending to it.
    if ($null -eq $in.Fresh) { $in.Fresh = ($in.Value.Length -gt 0) }
    if ($kn -eq "Escape") { $script:Edit = $null; return }
    if ($kn -eq "Enter") {
        $script:Edit = $null
        Apply-Input $in $in.Value
        return
    }
    if ($kn -eq "Backspace") {
        $in.Fresh = $false
        if ($in.Value.Length -gt 0) { $in.Value = $in.Value.Substring(0, $in.Value.Length - 1) }
        return
    }
    $c = $k.KeyChar
    if ($c -and [int][char]$c -ge 32) {
        if ($in.Fresh) { $in.Value = "$c"; $in.Fresh = $false }
        else { $in.Value += $c }
    }
}

function Handle-ConfirmKey($k) {
    $c = $script:Confirm
    if (-not $c) { return }
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    if ($kc -eq "Y") {
        $script:Confirm = $null
        switch ("$($c.Kind)") {
            "quit" {
                if ($c.Port) { }
                $script:Quit = $true
            }
            "stop" {
                $n = Stop-Server $c.Port
                Toast ("stopped " + $n + " process tree(s)")
            }
            "build-plain" { Request-Build }
            "remove-model" { Remove-ModelByIndex $c.Index; Toast ("removed " + $c.Title) }
            "cancel-task" {
                if ($script:Task -and -not $script:Task.Done) { Kill-Task; Toast "cancelled" }
                else { Toast "already finished" }
            }
            default {
                if ($c.Yes) { try { & $c.Yes } catch { Toast $_.Exception.Message } }
            }
        }
        return
    }
    if ($kc -eq "N" -or $kn -eq "Escape") { $script:Confirm = $null; return }
}

function Invoke-TabKey($k) {
    switch ($script:Tab) {
        "Models"       { return (Handle-ModelsKey $k) }
        "Build"        { return (Handle-BuildKey $k) }
        "Server"       { return (Handle-ServerKey $k) }
        "Architecture" { return (Handle-ArchKey $k) }
        "Heat Map"     { return (Handle-ExpertsKey $k) }
        "Update"  { return (Handle-UpdateKey $k) }
        default   { return (Handle-DashboardKey $k) }
    }
}

function Handle-Key($k) {
    if ($script:Edit) { Handle-InputKey $k; return }
    if ($script:Confirm) { Handle-ConfirmKey $k; return }
    switch ($script:Mode) {
        "task"    { Handle-TaskKey $k; return }
        "editor"  { Handle-EditorKey $k; return }
        "preset"  { Handle-PresetKey $k; return }
        "picker"  { Handle-PickerKey $k; return }
        "logview" { Handle-LogViewKey $k; return }
        "setup"   { Handle-SetupKey $k; return }
    }
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    if ($kn -eq "Tab") {
        if (Is-Shift $k) { Step-Tab -1 } else { Step-Tab 1 }
        return
    }
    if ($kn -match '^F([1-6])$') { $script:Tab = $script:Tabs[[int]$Matches[1] - 1]; $script:Focus = "tabs"; return }
    if ($kc -eq "[") { Step-Tab -1; return }
    if ($kc -eq "]") { Step-Tab 1; return }
    if ($kc -eq "Q") { Request-Quit; return }

    if ($script:Focus -eq "tabs") {
        if ($kc -eq "A" -or $kn -eq "LeftArrow") { Step-Tab -1; return }
        if ($kc -eq "D" -or $kn -eq "RightArrow") { Step-Tab 1; return }
        if ($kc -eq "S" -or $kn -eq "DownArrow" -or $kn -eq "Enter") { $script:Focus = "body"; return }
        if ($kn -eq "Escape") {
            if ($script:Tab -ne "Launchers") { $script:Tab = "Launchers"; $script:Focus = "tabs" }
        }
        return
    }

    if ($kc -eq "A") { Step-Tab -1; return }
    if ($kc -eq "D") { Step-Tab 1; return }
    $handled = Invoke-TabKey $k
    if ($handled) { return }
    if ($kn -eq "LeftArrow") { Step-Tab -1; return }
    if ($kn -eq "RightArrow") { Step-Tab 1; return }
    if ($kn -eq "UpArrow" -or $kc -eq "W") { $script:Focus = "tabs"; return }
    if ($kn -eq "Escape") {
        $script:Focus = "tabs"
        if ($script:Tab -ne "Launchers") { $script:Tab = "Launchers" }
        return
    }
}
