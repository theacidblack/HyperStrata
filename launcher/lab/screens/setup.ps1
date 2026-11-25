# HyperStrata lab - first start: choose a model folder and fill the covered models.

function Get-ModelBlurb($m) {
    $q = Get-QuantTag ("$($m.title) $($m.name)")
    if (-not $q) { $q = "$($m.title)" }
    if ($m.family -eq "flint") { return ($q + ": Flint 40B A2.5B, dense, no draft model, temp 1.0") }
    if ($m.family -eq "inkling2") { return ($q + ": Inkling 2 Mini, loop layout, q4_0 KV only") }
    if ($m.family -eq "tiel36") { return ($q + ": Cyber-Tiel coder distill of Qwen 3.6, native MTP draft") }
    return ($q + ": Qwen 3.6 35B A3B, native MTP draft, vision when an mmproj is paired")
}

function Get-QuantTag([string]$s) {
    if (-not $s) { return "" }
    if ($s -match '(?i)(Q[0-9]+_K_[A-Z0-9_]+|Q[0-9]+_[0-9]+|Q[0-9]+_K)') { return $Matches[1].ToUpperInvariant() }
    return ""
}

function Get-MatchScore($m, $file) {
    $mt = Get-QuantTag ("$($m.title) $($m.name)")
    $ft = Get-QuantTag "$($file.Name)"
    if (-not $mt -or -not $ft -or $mt -ne $ft) { return -1 }
    $score = 0
    if ((Get-FamilyGuess "$($file.Name)") -eq $m.family) { $score += 10 }
    $hay = ("$($m.title) $($m.name)").ToLowerInvariant()
    $name = "$($file.Name)".ToLowerInvariant()
    foreach ($w in @("qwen", "tiel", "flint", "inkling", "kat")) {
        if ($hay.Contains($w) -and $name.Contains($w)) { $score += 4 }
    }
    if ($name -match '(?i)mtp' -and $hay -match 'mtp') { $score += 2 }
    return $score
}

function Update-SetupMatch {
    $s = $script:Setup
    if (-not $s) { return 0 }
    $used = @{}
    $matched = 0
    foreach ($m in @($script:Cat.models)) {
        if ($m.gguf -and (Test-Path -LiteralPath $m.gguf)) {
            $used[$m.gguf] = $true
            $matched++
        }
    }
    foreach ($m in @($script:Cat.models)) {
        if ($m.gguf -and (Test-Path -LiteralPath $m.gguf)) { continue }
        $best = $null
        $bestScore = -1
        foreach ($f in @($s.Files)) {
            if ($used.ContainsKey($f.Path)) { continue }
            $sc = Get-MatchScore $m $f
            if ($sc -gt $bestScore) { $bestScore = $sc; $best = $f }
        }
        if ($best -and $bestScore -ge 10) {
            $m.gguf = $best.Path
            if ($best.Family) { $m.family = $best.Family }
            if ($best.Mmproj) { $m.mmproj = $best.Mmproj; $m.vision = $true }
            else { $m.mmproj = ""; $m.vision = $false }
            $used[$best.Path] = $true
            $matched++
        }
    }
    $s.Matched = $matched
    return $matched
}

function Scan-SetupFolder([string]$dir) {
    $s = $script:Setup
    if (-not $s) { return }
    $lay = Get-Layout
    $msg = "  Scanning " + $dir + "  ...  this can take a minute on a large folder."
    Paint $lay @{ Body = @("", "", $msg, "", "  The lab reads file names only. It opens no model."); Hint = ""; Title = "First start" }
    $s.Scanned = $dir
    $s.Files = @(Get-Discovered @($dir))
    $s.Stage = "match"
    $s.Sel = 0
    [void](Update-SetupMatch)
}

function Select-FolderDialog {
    try {
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
        $d = New-Object System.Windows.Forms.FolderBrowserDialog
        $d.Description = "Choose the folder that holds your model files"
        $d.ShowNewFolderButton = $false
        if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { return $d.SelectedPath }
    } catch { }
    return ""
}

function Start-Setup {
    $folders = @((Join-Path $LabHome "models")) + @(Get-SearchRoots)
    $folders = @($folders | Select-Object -Unique)
    $script:Setup = @{ Stage = "folder"; FolderSel = 0; Folders = @($folders); Files = @(); Sel = 0; Scanned = ""; Matched = 0 }
    $script:Mode = "setup"
    $script:Focus = "body"
}

function Finish-Setup([bool]$save) {
    $s = $script:Setup
    if ($save) {
        foreach ($m in @($script:Cat.models)) {
            if ($m.vision -and (-not $m.mmproj -or -not (Test-Path -LiteralPath $m.mmproj))) {
                $m.vision = $false
                $m.mmproj = ""
            }
        }
        Save-Catalog $script:Cat
        Reload-Catalog
        $total = @($script:Cat.models).Count
        $ready = 0
        $firstReady = $null
        foreach ($m in @($script:Cat.models)) {
            if ($m.gguf -and (Test-Path -LiteralPath $m.gguf)) {
                $ready++
                if (-not $firstReady) { $firstReady = $m }
            }
        }
        Toast ("models ready: " + $ready + " of " + $total)
    } else {
        Toast "pick model files later: Models tab, O for a folder"
    }
    $script:Setup = $null
    $script:Mode = "tab"
    if ($save -and $firstReady) {
        $script:Tab = "Dashboard"
        Toast ("Ready. Press Enter to start " + $firstReady.title)
    } else {
        $script:Tab = "Models"
    }
    $script:Focus = "body"
    if (-not (Test-Path $script:Engine)) { Request-TunedBuild }
}

function Screen-Setup($lay) {
    $s = $script:Setup
    $body = New-Object System.Collections.ArrayList
    [void]$body.Add("")
    if ($s.Stage -eq "folder") {
        [void]$body.Add("  " + (C $script:Accent "First start.") + (C $script:Text "  Where are your model files?"))
        [void]$body.Add("  " + (Mute "Pick the folder that holds your model files. A model file ends in .gguf and is bigger than 200 MB."))
        [void]$body.Add("  " + (Mute "The lab links each picture file (mmproj) to its model and fills the models it can run."))
        [void]$body.Add("  " + (Mute "You need at least one model file. If you have none, stop and download one first."))
        [void]$body.Add("")
        [void]$body.Add("  " + (Mute "    FOLDER"))
        $folders = @($s.Folders)
        $room = [Math]::Max(1, $lay.Body - 8)
        $first = 0
        if ($s.FolderSel -ge $room) { $first = $s.FolderSel - $room + 1 }
        $i = $first
        while ($i -lt $folders.Count -and $body.Count -lt ($lay.Body - 3)) {
            $f = "$($folders[$i])"
            if ($f.Length -gt ($lay.Inner - 8)) { $f = $f.Substring(0, [Math]::Max(1, $lay.Inner - 11)) + "..." }
            if ($i -eq $s.FolderSel) {
                [void]$body.Add((Row-Sel ("  > " + $f) $lay.Inner))
            } else {
                [void]$body.Add("    " + (C $script:Text $f))
            }
            $i++
        }
        [void]$body.Add("")
        [void]$body.Add("  " + (Mute "B opens a folder picker.  M types a folder that is not in the list."))
        if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        $hint = (Hints @(@("w/s", "select"), @("enter", "scan folder"), @("c", "create"), @("b", "browse"), @("m", "type folder"), @("esc", "skip")))
        return @{ Body = @($body); Hint = $hint; Title = "First start" }
    }
    [void]$body.Add("  " + (C $script:Accent ("Scanned ")) + (C $script:Text $s.Scanned))
    [void]$body.Add("  " + (Mute ("Found " + @($s.Files).Count + " model files. Matched " + $s.Matched + " of " + @($script:Cat.models).Count + " covered models.")))
    if (@($s.Files).Count -eq 0) {
        [void]$body.Add("  " + (C $script:Warn "No usable model files here. The lab needs one .gguf bigger than 200 MB."))
        $where = "$($s.Scanned)"
        if ($where.Length -gt ($lay.Inner - 30)) { $where = "..." + $where.Substring($where.Length - ($lay.Inner - 33)) }
        [void]$body.Add("  " + (Mute ("Put one in " + $where + ", then press R.")))
        [void]$body.Add("  " + (Mute "C creates the lab's own models folder. F picks another folder."))
    }
    [void]$body.Add("")
    $nw = [Math]::Max(10, $lay.Inner - 34)
    [void]$body.Add("  " + (Mute ("    " + "LAUNCHER".PadRight($nw) + "  " + "FILE")))
    $i = 0
    foreach ($m in @($script:Cat.models)) {
        if ($body.Count -ge ($lay.Body - 3)) { break }
        $title = "$($m.title)"
        if ($title.Length -gt $nw) { $title = $title.Substring(0, [Math]::Max(1, $nw - 3)) + "..." }
        $file = "not set"
        if ($m.gguf) { $file = Split-Path -Leaf $m.gguf }
        if ($m.gguf -and $m.vision) { $file += "  +pics" }
        if ($file.Length -gt 30) { $file = $file.Substring(0, 27) + "..." }
        if ($i -eq $s.Sel) {
            [void]$body.Add((Row-Sel ("  > " + $title.PadRight($nw) + "  " + $file) $lay.Inner))
        } else {
            $col = $script:Warn
            if ($m.gguf) { $col = $script:Ok }
            [void]$body.Add("    " + (C $script:Text $title.PadRight($nw)) + "  " + (C $col $file))
        }
        $i++
    }
    [void]$body.Add("")
    $selModel = $null
    if ($s.Sel -ge 0 -and $s.Sel -lt @($script:Cat.models).Count) { $selModel = @($script:Cat.models)[$s.Sel] }
    if ($selModel) {
        $blurb = Get-ModelBlurb $selModel
        if (("  " + $blurb).Length -gt $lay.Inner) { $blurb = $blurb.Substring(0, [Math]::Max(1, $lay.Inner - 6)) + "..." }
        [void]$body.Add("  " + (C $script:Accent2 "this: ") + (Mute $blurb))
    }
    [void]$body.Add("  " + (Mute "Enter saves the launchers.  E edits the selected one."))
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Hints @(@("w/s", "select"), @("enter", "save"), @("r", "rescan"), @("e", "edit"), @("a", "match"), @("p", "pick file"), @("m", "path"), @("f", "folder"), @("esc", "skip")))
    return @{ Body = @($body); Hint = $hint; Title = "First start" }
}

function Handle-SetupKey($k) {
    $s = $script:Setup
    if (-not $s) { $script:Mode = "tab"; return }
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    if ($kn -eq "Escape") {
        if ($s.Stage -eq "match") { $s.Stage = "folder"; return }
        Finish-Setup $false
        return
    }

    if ($s.Stage -eq "folder") {
        $folders = @($s.Folders)
        if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($s.FolderSel -gt 0) { $s.FolderSel-- }; return }
        if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($s.FolderSel -lt $folders.Count - 1) { $s.FolderSel++ }; return }
        if ($kc -eq "M") {
            $script:Edit = @{ Prompt = "model folder"; Value = ""; Kind = "setup-folder"; Key = ""; Model = $null }
            return
        }
        if ($kc -eq "B") {
            $picked = Select-FolderDialog
            if ($picked) { Scan-SetupFolder $picked }
            return
        }
        if ($kc -eq "C") {
            $md = Join-Path $LabHome "models"
            if (-not (Test-Path -LiteralPath $md)) { New-Item -ItemType Directory -Path $md -Force | Out-Null }
            Scan-SetupFolder $md
            Toast ("created " + $md + " - put a .gguf there, then press R")
            return
        }
        if ($kn -eq "Enter" -and $folders.Count -gt 0) {
            Scan-SetupFolder "$($folders[$s.FolderSel])"
            return
        }
        return
    }

    $all = @($script:Cat.models)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($s.Sel -gt 0) { $s.Sel-- }; return }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($s.Sel -lt $all.Count - 1) { $s.Sel++ }; return }
    if ($kc -eq "A") { [void](Update-SetupMatch); Toast ("matched " + $s.Matched + " models"); return }
    if ($kc -eq "R" -and $s.Scanned) { Scan-SetupFolder $s.Scanned; return }
    if ($kc -eq "E" -and $all.Count -gt 0) {
        Save-Catalog $script:Cat
        Reload-Catalog
        $script:EditIndex = $s.Sel
        $script:Field = 0
        $script:Mode = "editor"
        return
    }
    if ($kc -eq "F") { $s.Stage = "folder"; return }
    if ($kc -eq "P" -and $all.Count -gt 0) { Open-Picker $all[$s.Sel] "setup" 0; return }
    if ($kc -eq "M" -and $all.Count -gt 0) {
        $script:Edit = @{ Prompt = "GGUF path"; Value = "$($all[$s.Sel].gguf)"; Kind = "setup-path"; Key = ""; Model = $all[$s.Sel] }
        return
    }
    if ($kn -eq "Enter") { Finish-Setup $true; return }
}
