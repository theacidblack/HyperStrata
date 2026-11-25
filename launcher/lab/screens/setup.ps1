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
    if ($file.Arch -and -not (Test-ArchFamily $file.Arch $m.family)) { return -1 }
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
    $script:Cat.models = @(Sync-CatalogFromFiles $s.Files)
    [void](Update-SetupMatch)
    $s.Matched = @($script:Cat.models | Where-Object { $_.gguf -and (Test-Path -LiteralPath $_.gguf) }).Count
}

function Get-ForegroundWindow {
    try {
        if (-not ("Lab32.Win" -as [type])) {
            Add-Type -Namespace Lab32 -Name Win -MemberDefinition @"
[DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
"@ -ErrorAction Stop
        }
        return [Lab32.Win]::GetForegroundWindow()
    } catch { return [IntPtr]::Zero }
}

# The real Windows folder chooser, owned by the lab's window so it comes to the
# front. Ok=false means the dialog could not open at all (no shell, no COM),
# which is the only case where the built-in browser is offered.
function Select-FolderDialog([string]$start) {
    try {
        $shell = New-Object -ComObject Shell.Application -ErrorAction Stop
        $hwnd = Get-ForegroundWindow
        $root = 0
        if ($start -and (Test-Path -LiteralPath $start -PathType Container)) { $root = $start }
        $flags = 0x0001 -bor 0x0040
        $f = $shell.BrowseForFolder([int64]$hwnd, "Choose the folder that holds your model files", $flags, $root)
        if ($f) { return @{ Ok = $true; Path = [string]$f.Self.Path } }
        return @{ Ok = $true; Path = "" }
    } catch { }
    return @{ Ok = $false; Path = "" }
}

function Select-GgufFile([string]$start) {
    return (Select-FileDialog $start "GGUF model (*.gguf)|*.gguf|All files (*.*)|*.*" "Choose the model file")
}

function Get-BrowseItems([string]$path) {
    $out = New-Object System.Collections.ArrayList
    if (-not $path) {
        foreach ($d in @([IO.DriveInfo]::GetDrives())) {
            if (-not $d.IsReady) { continue }
            [void]$out.Add(@{ Name = $d.Name; Path = $d.Name })
        }
        return @($out)
    }
    $up = ""
    try {
        $p = (Get-Item -LiteralPath $path -Force -ErrorAction Stop).Parent
        if ($p) { $up = $p.FullName }
    } catch { }
    [void]$out.Add(@{ Name = ".."; Path = $up })
    try {
        foreach ($d in @(Get-ChildItem -LiteralPath $path -Directory -Force -ErrorAction Stop | Sort-Object Name)) {
            if ($d.Name -eq "System Volume Information" -or $d.Name -eq '$RECYCLE.BIN') { continue }
            [void]$out.Add(@{ Name = $d.Name; Path = $d.FullName })
        }
    } catch { }
    return @($out)
}

function Start-Browse([string]$path) {
    $s = $script:Setup
    if (-not $s) { return }
    if ($path -and -not (Test-Path -LiteralPath $path -PathType Container)) { $path = "" }
    $s.Stage = "browse"
    $s.BrowsePath = "$path"
    $s.BrowseSel = 0
    $s.BrowseItems = @(Get-BrowseItems "$path")
}

function Start-Setup {
    $folders = @(Get-ModelFolders) + @(Get-SearchRoots)
    $folders = @($folders | Select-Object -Unique)
    $script:Setup = @{ Stage = "folder"; FolderSel = 0; Folders = @($folders); Files = @(); Sel = 0; Scanned = ""; Matched = 0; BrowsePath = ""; BrowseSel = 0; BrowseItems = @() }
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
        # Only rows whose file is here, and only architectures the engine runs.
        $script:Cat.models = @($script:Cat.models | Where-Object { $_.gguf -and (Test-Path -LiteralPath $_.gguf) -and ("$($_.arch)" -in @("qwen35moe","clover_moe","flint","inkling2","inkling2_loop")) })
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
    if ($s.Stage -eq "browse") {
        [void]$body.Add("  " + (C $script:Accent "Choose the folder that holds your model files."))
        $p = "$($s.BrowsePath)"
        if (-not $p) { $p = "this PC" }
        if ($p.Length -gt ($lay.Inner - 4)) { $p = "..." + $p.Substring($p.Length - ($lay.Inner - 7)) }
        [void]$body.Add("  " + (C $script:Text $p))
        [void]$body.Add("")
        $items = @($s.BrowseItems)
        $room = [Math]::Max(1, $lay.Body - 7)
        $first = 0
        if ($s.BrowseSel -ge $room) { $first = $s.BrowseSel - $room + 1 }
        $i = $first
        while ($i -lt $items.Count -and $body.Count -lt ($lay.Body - 2)) {
            if ($i -eq $s.BrowseSel) { [void]$body.Add((Row-Sel ("  > " + [string]$items[$i].Name) $lay.Inner)) }
            else { [void]$body.Add("    " + (C $script:Text ([string]$items[$i].Name))) }
            $i++
        }
        if ($items.Count -eq 0) { [void]$body.Add("  " + (Mute "No folders here.")) }
        [void]$body.Add("")
        [void]$body.Add("  " + (Mute "C uses the folder shown above. Enter opens a folder. D lists drives."))
        if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        $hint = (Hints @(@("w/s", "move"), @("enter", "open"), @("c", "use this folder"), @("d", "drives"), @("backspace", "up"), @("esc", "back")))
        return @{ Body = @($body); Hint = $hint; Title = "First start" }
    }
    if ($s.Stage -eq "folder") {
        [void]$body.Add("  " + (C $script:Accent "First start.") + (C $script:Text "  Where are your model files?"))
        [void]$body.Add("  " + (Mute "Add the folders that hold your model files. A model file ends in .gguf and is bigger than 200 MB."))
        [void]$body.Add("  " + (Mute "The lab links each picture file (mmproj) to its model and fills the models it can run."))
        [void]$body.Add("  " + (Mute "You need at least one model file. If you have none, stop and download one first."))
        [void]$body.Add("")
        [void]$body.Add("  " + (Mute "    FOLDER"))
        $folders = @($s.Folders)
        if ($folders.Count -eq 0) {
            [void]$body.Add("  " + (Mute "no folders yet: A adds the folder that holds your models."))
            [void]$body.Add("")
        }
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
        [void]$body.Add("  " + (Mute "A adds a folder, D removes one from the list.  Enter scans the selected folder."))
        if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        $hint = (Hints @(@("w/s", "select"), @("enter", "scan"), @("a", "add folder"), @("d", "remove"), @("c", "create"), @("esc", "skip")))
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
    [void]$body.Add("    " + (Mute ("LAUNCHER".PadRight($nw) + "  " + "FILE")))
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

    if ($s.Stage -eq "browse") {
        $items = @($s.BrowseItems)
        if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($s.BrowseSel -gt 0) { $s.BrowseSel-- }; return }
        if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($s.BrowseSel -lt $items.Count - 1) { $s.BrowseSel++ }; return }
        if ($kc -eq "D") { Start-Browse ""; return }
        if ($kc -eq "C" -and $s.BrowsePath) { Scan-SetupFolder $s.BrowsePath; return }
        if ($kn -eq "Enter" -and $items.Count -gt 0) { Start-Browse ([string]$items[$s.BrowseSel].Path); return }
        if ($kn -eq "Escape" -or $kn -eq "Backspace" -or $kn -eq "LeftArrow") {
            if (-not $s.BrowsePath) { $s.Stage = "folder"; return }
            $up = ""
            try {
                $p = (Get-Item -LiteralPath $s.BrowsePath -Force -ErrorAction Stop).Parent
                if ($p) { $up = $p.FullName }
            } catch { }
            Start-Browse $up
            return
        }
        return
    }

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
        if ($kc -eq "A" -or $kc -eq "B") {
            $start = ""
            if ($folders.Count -gt 0) { $start = "$($folders[$s.FolderSel])" }
            if ($start -and -not (Test-Path -LiteralPath $start -PathType Container)) { $start = "" }
            $pick = Select-FolderDialog $start
            if ($pick.Ok) {
                if ($pick.Path) {
                    [void](Add-ModelFolder $pick.Path)
                    $s.Folders = @(Get-ModelFolders)
                    $s.FolderSel = [Math]::Max(0, @($s.Folders).Count - 1)
                    Scan-SetupFolder $pick.Path
                }
                return
            }
            Start-Browse $start
            return
        }
        if ($kc -eq "D" -and $folders.Count -gt 0) {
            $gone = "$($folders[$s.FolderSel])"
            [void](Remove-ModelFolder $gone)
            $s.Folders = @(Get-ModelFolders)
            if ($s.FolderSel -ge @($s.Folders).Count) { $s.FolderSel = [Math]::Max(0, @($s.Folders).Count - 1) }
            Toast ("removed from the list: " + $gone)
            return
        }
        if ($kc -eq "C") {
            $md = Join-Path $LabHome "models"
            if (-not (Test-Path -LiteralPath $md)) { New-Item -ItemType Directory -Path $md -Force | Out-Null }
            [void](Add-ModelFolder $md)
            $s.Folders = @(Get-ModelFolders)
            $s.FolderSel = [Math]::Max(0, @($s.Folders).Count - 1)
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
    if ($kc -eq "P" -and $all.Count -gt 0) {
        $picked = Select-GgufFile "$($all[$s.Sel].gguf)"
        if ($picked) { $all[$s.Sel].gguf = $picked; [void](Update-SetupMatch); return }
        Open-Picker $all[$s.Sel] "setup" 0
        return
    }
    if ($kc -eq "M" -and $all.Count -gt 0) {
        $script:Edit = @{ Prompt = "GGUF path"; Value = "$($all[$s.Sel].gguf)"; Kind = "setup-path"; Key = ""; Model = $all[$s.Sel] }
        return
    }
    if ($kn -eq "Enter") { Finish-Setup $true; return }
}
