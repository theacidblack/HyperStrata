# HyperStrata lab - keyboard, overlays and dispatch.
#
# One rule set for every page: W/S move up and down, A/D move sideways only on
# a page with a sideways axis and do nothing on the others. Tab is the only tab
# key and it loops. There is no separate tab-bar focus, so a key never changes
# meaning because of where the cursor was left. The key table lives in keys.ps1.

function Get-KeyChar($k) {
    if ($null -eq $k.KeyChar) { return "" }
    $c = [string]$k.KeyChar
    if ($c.Length -eq 0) { return "" }
    if ([int][char]$c -lt 32) { return "" }
    return $c.ToUpperInvariant()
}

function Is-Shift($k) { return (($k.Modifiers -band [ConsoleModifiers]::Shift) -ne 0) }

# Run logs are opt-in, so the Logs tab exists only when they are on. Every
# list that walks the tabs reads these, never the raw table.
function Get-VisibleTabs {
    if (Test-RunLogsOn) { return @($script:Tabs) }
    return @(@($script:Tabs) | Where-Object { $_ -ne "Logs" })
}

function Get-VisibleTabShort {
    if (Test-RunLogsOn) { return @($script:TabShort) }
    return @(@($script:TabShort) | Where-Object { $_ -ne "Logs" })
}

function Get-AllTabs { return @(Get-VisibleTabs) + @($script:TabsRight) }

function Step-Tab([int]$d) {
    $all = @(Get-AllTabs)
    $i = [Array]::IndexOf($all, $script:Tab)
    if ($i -lt 0) { $i = 0 }
    $i = ($i + $d + $all.Count) % $all.Count
    $script:Tab = $all[$i]
    $script:Focus = "body"
    if ($script:Tab -eq "Logs" -and (Get-Command Focus-RunLog -ErrorAction SilentlyContinue)) { Focus-RunLog }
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
    if ($info.Running) {
        if ($script:RunProcId) { $what = "stop the model and leave the lab?" }
        else { $what = "leave the lab? a server that was already running stays on" }
    }
    $script:Confirm = @{ Text = $what; Kind = "quit" }
}

# Ctrl+C arrives as a key, so it uses the same question and the same y/n/Esc
# answers as q. A second Ctrl+C never stacks a second question.
function Request-CtrlC {
    if ($script:Confirm) { return }
    $script:Confirm = @{ Text = "stop the lab?"; Kind = "quit" }
}

# A modal belongs to the page it opened on. When a task or the setup step takes
# the screen asynchronously, every question, text box and picker left over from
# the old page goes with it. Help and the run itself are not modals.
function Clear-Modal {
    $script:Confirm = $null
    $script:Edit = $null
    $script:FlagEdit = $null
    $script:Picker = $null
    $script:EnginePick = $false
    $script:CorePick = $false
}

# A remove question keeps the row it was asked about, not a bare position: the
# catalog can be replaced while the question waits. The id answers when it is
# carried; otherwise the captured title must still sit at that index.
function Resolve-ConfirmModelIndex($c) {
    if (-not $script:Cat) { return -1 }
    $all = @($script:Cat.models)
    $id = "$($c.Id)"
    if ($id) {
        for ($i = 0; $i -lt $all.Count; $i++) {
            if ("$($all[$i].id)" -eq $id) { return $i }
        }
        return -1
    }
    $i = [int]$c.Index
    if ($i -lt 0 -or $i -ge $all.Count) { return -1 }
    if ("$($all[$i].title)" -ne "$($c.Title)") { return -1 }
    return $i
}

function Get-ServerPortNow {
    # A run that started a second ago is not in the 15-second cache, and a run
    # whose process scan misses still holds its port. The port decides, so this
    # never answers "nothing is running" for a live run.
    $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }
    $info = Get-ServerInfoCached
    $port = $info.Port
    if ($info.Running) {
        if (-not $port) { $port = 8080 }
        return [int]$port
    }
    if ($port -and (Get-PortState $port)) { return [int]$port }
    if (Get-PortState 8080) { return 8080 }
    return $null
}

function Clear-RunState {
    # The run's live state goes with the run: its cache, its wrapper id and its
    # log tail. Called only after Stop-Server reports the port clear.
    $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }
    $script:RunProcId = $null
    $script:RunLauncherId = ""
    $script:RunTail = @{ File = ""; Len = [long]0; Rest = ""; Lines = @() }
    $script:RunTailAt = [datetime]::MinValue
    $script:RunTap = $null
    $script:RunTapAt = [datetime]::MinValue
    $script:SrvOff = 0
    # With run logs off the run's files were only for the live view; the run is
    # over, so they go with it.
    Clear-RunTempLogs
}

function Request-Stop {
    $port = Get-ServerPortNow
    if (-not $port) { Toast "nothing is running"; return }
    $holder = Get-PortHolder $port
    if ($holder -and -not $holder.IsServer) {
        Toast (Get-ForeignRefusal $port $holder)
        return
    }
    $script:Confirm = @{ Text = "stop the lab's server, unload the model, and free the card?"; Kind = "stop"; Port = [int]$port }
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
        if ($key -eq "kv") {
            $list = @(Get-KvFormats $m)
            $pick = ""
            foreach ($x in $list) { if ("$x" -eq $v.ToLowerInvariant()) { $pick = "$x" } }
            if (-not $pick) {
                Toast ("KV must be one of: " + ($list -join ", "))
                return
            }
            $old = $m.kv
            $m.kv = $pick
            $kvRow = Get-FlagRowForField "kv"
            if ($kvRow) { [void](Set-FlagRowValue $m $kvRow $pick) }
            try { Save-Catalog $script:Cat } catch {
                $m.kv = $old
                Toast ("the change was not saved: " + $_.Exception.Message)
                return
            }
            $script:EditorSavedAt = (Get-Date).ToString("HH:mm:ss")
            Reload-Catalog
            Toast ("KV " + $pick)
            return
        }
        $intKeys = @("ctx", "threads", "batch", "window", "tail_skip", "swaps", "port", "vram_reserve")
        $fltKeys = @("temp", "top_p", "top_k", "min_p", "presence")
        $old = $m.$key
        if ($intKeys -contains $key) {
            if ($v -notmatch '^\d+$') { Toast "enter a whole number"; return }
            $m.$key = [int]$v
        } elseif ($fltKeys -contains $key) {
            $f = ConvertTo-LabDouble $v
            if ($null -eq $f) { Toast "enter a number"; return }
            $m.$key = $f
        } else {
            $m.$key = $v
        }
        # A field with an engine flag is written through the flag map as well, or
        # the run config (built from that map) keeps the old number while the
        # fields pane shows the new one.
        $flagRow = $null
        if (Get-Command Get-FlagRowForField -ErrorAction SilentlyContinue) { $flagRow = Get-FlagRowForField $key }
        if ($flagRow) { [void](Set-FlagRowValue $m $flagRow "$($m.$key)") }
        try { Save-Catalog $script:Cat } catch {
            $m.$key = $old
            Toast ("the change was not saved: " + $_.Exception.Message)
            return
        }
        $script:EditorSavedAt = (Get-Date).ToString("HH:mm:ss")
        Reload-Catalog
        Toast ("set " + $key)
        return
    }
    if ($in.Kind -eq "preset-field") {
        if (-not $script:PEdit) { return }
        $f = Get-PEditField "$($in.Key)"
        if (-not $f) { return }
        if ($f.kind -eq "int" -and $v -notmatch '^\d+$' -and $v -ne "") { Toast "enter a whole number"; return }
        if ($f.kind -eq "float" -and $v -notmatch '^\d+(\.\d+)?$' -and $v -ne "") { Toast "enter a number"; return }
        if ($f.kind -eq "kv" -and $v -ne "") {
            $row = Get-ArchRow "$($script:PEdit.Family)"
            $list = @("q4_0", "q8_0", "fp16")
            if ($row) { $list = @($row.KvFormats) }
            if ($list -notcontains "$($v.ToLowerInvariant())") { Toast ("KV must be one of: " + ($list -join ", ")); return }
            $v = $v.ToLowerInvariant()
        }
        Set-PEditValue "$($f.k)" $v
        Toast ("set " + $f.label)
        return
    }
    if ($in.Kind -eq "preset-save") {
        if ([string]::IsNullOrWhiteSpace($v)) { Toast "enter a preset name"; return }
        $m = $null
        if ($script:EditIndex -ge 0 -and $script:EditIndex -lt @($script:Cat.models).Count) { $m = @($script:Cat.models)[$script:EditIndex] }
        if (-not $m) { return }
        $fields = Get-PresetFieldsFromModel $m
        if (-not (Save-UserPreset "$($m.family)" $v $fields)) { return }
        Set-RowField $m "preset" $v
        if (Save-EditorChange) { Reload-Catalog }
        $script:Mode = "editor"
        Toast ("saved preset " + $v)
        return
    }
    if ($in.Kind -eq "build") {
        $b = Get-BuildCached
        if ($in.Key -eq "jobs" -and $v -notmatch '^\d+$') { Toast "enter a whole number"; return }
        if ($in.Key -eq "dir") {
            if ($v -notmatch '^build-[A-Za-z0-9._-]+$' -or $v -match '\.\.') { Toast "use a folder name like build-hyper"; return }
        }
        if ($v.Length -eq 0) { return }
        $old = $b.($in.Key)
        $b.($in.Key) = $v
        try { Save-BuildConfig $b } catch {
            $b.($in.Key) = $old
            Toast ("the change was not saved: " + $_.Exception.Message)
            return
        }
        Toast ("set " + $in.Key)
        return
    }
    if ($in.Kind -eq "engine-keep") {
        if ($v.Length -eq 0) { return }
        Set-EngineKeepFromInput $v
        return
    }
    if ($in.Kind -eq "migrate") {
        if ($v.Length -eq 0) { return }
        Request-Migrate $v
        return
    }
    if ($in.Kind -eq "engine-path") {
        if ($v.Length -eq 0) { return }
        Request-EngineInstall $v
        return
    }
    if ($in.Kind -eq "source-path") {
        if ($v.Length -eq 0) { return }
        Request-EngineBuild $v
        return
    }
    if ($in.Kind -eq "update-path") {
        if ($v.Length -eq 0) { return }
        Update-EnginePath $v
        return
    }
    if ($in.Kind -eq "export-dir") {
        if ($v.Length -eq 0) { return }
        $p = ""
        if ($in.Model) { $p = "$($in.Model.Path)" }
        Export-LogTo $p $v
        return
    }
    if ($in.Kind -eq "folder-add") {
        if ($v.Length -eq 0) { return }
        if (-not (Test-Path -LiteralPath $v -PathType Container)) { Toast "that folder does not exist"; return }
        try { [void](Add-ModelFolder $v) } catch {
            Toast ("the change was not saved: " + $_.Exception.Message)
            return
        }
        Toast ("folder added: " + $v)
        return
    }
    if ($in.Kind -eq "picker-path") {
        if ($v.Length -eq 0) { return }
        $m = $in.Model
        if ($m) {
            if (-not (Test-Path $v)) { Toast "that path does not exist"; return }
            $oldG = $m.gguf; $oldF = $m.family; $oldM = $m.mmproj
            $m.gguf = $v
            $fam = Get-FamilyGuess (Split-Path -Leaf $v)
            if ($fam) { $m.family = $fam }
            $mm = Find-Mmproj $v
            if ($mm) { $m.mmproj = $mm }
            try { Save-Catalog $script:Cat } catch {
                $m.gguf = $oldG; $m.family = $oldF; $m.mmproj = $oldM
                Toast ("the change was not saved: " + $_.Exception.Message)
                return
            }
            Reload-Catalog
            Toast "path set"
        }
        $script:Picker = $null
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
        try { Save-Catalog $script:Cat } catch {
            $script:Cat.models = @($script:Cat.models | Where-Object { "$($_.id)" -ne "$($new.id)" })
            Toast ("the change was not saved: " + $_.Exception.Message)
            return
        }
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
    $ctrlS = ($kn -eq "S" -and (($k.Modifiers -band [ConsoleModifiers]::Control) -ne 0))
    if ($kn -eq "Enter" -or $ctrlS) {
        $script:Edit = $null
        Apply-Input $in $in.Value
        # Ctrl+S means save, not just apply. A preset field is written on the
        # way out, so the key never leaves the change in memory only.
        if ($ctrlS -and "$($in.Kind)" -eq "preset-field") {
            if (Get-Command Save-PEdit -ErrorAction SilentlyContinue) { [void](Save-PEdit) }
        }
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

function Handle-HelpKey($k) {
    # Help owns every key. Only Esc, Backspace and ? close it; the navigation
    # keys scroll the list by one row, one page, or to an end. Any other key is
    # consumed here, so a stray letter never reaches a page action.
    $kn = $k.Key.ToString()
    if ($kn -eq "Escape" -or $kn -eq "Backspace") {
        $script:HelpOpen = $false
        $script:HelpOff = 0
        return
    }
    $kc = Get-KeyChar $k
    if ($kc -eq "?") {
        $script:HelpOpen = $false
        $script:HelpOff = 0
        return
    }
    $room = [int]$script:HelpRoom
    $lay = $script:Lay
    if (-not $lay) { $lay = Get-Layout }
    if ($room -lt 1) { $room = [Math]::Max(1, [int]$lay.Body) }
    $total = [int]$script:HelpTotal
    if ($total -lt 1) { $total = @(Get-HelpRows $lay).Count }
    $off = [int]$script:HelpOff
    $max = [Math]::Max(0, $total - $room)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { $off-- }
    elseif ($kn -eq "DownArrow" -or $kc -eq "S") { $off++ }
    elseif ($kn -eq "PageUp") { $off -= $room }
    elseif ($kn -eq "PageDown") { $off += $room }
    elseif ($kn -eq "Home") { $off = 0 }
    elseif ($kn -eq "End") { $off = $max }
    if ($off -lt 0) { $off = 0 }
    if ($off -gt $max) { $off = $max }
    $script:HelpOff = $off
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
                # Quitting unloads the model this lab started. A server that was
                # already running before this lab opened has no tree id, so it is
                # left alone.
                Stop-RunTreeNow
                Clear-RunTempLogs
                $script:Quit = $true
            }
            "stop" {
                $r = Stop-Server $c.Port
                if ($r -and $r.Ok) {
                    Clear-RunState
                    # The server task's only job was this run. Another task (a
                    # build) is left alone.
                    if ($script:Task) {
                        $kind = ""
                        try { $kind = "$($script:Task.Stages[$script:Task.Index].Kind)" } catch { }
                        if ($kind -eq "server") {
                            try { $script:Task.Done = $true; $script:Task.Ok = $false; $script:Task.Cancelled = $true } catch { }
                            $script:Task = $null
                        }
                    }
                    Toast "stopped; the model is unloaded and the card is free"
                } elseif ($r -and $r.Refused -and $r.Pending) {
                    # The stop runs in the background; show it rather than a
                    # frozen page. The name comes from the catalog when it has it.
                    $nm = "the model"
                    try {
                        $rm = Get-RunningModel
                        if ($rm) { $nm = "$($rm.title)" }
                    } catch { }
                    $script:Unloading = @{ Title = $nm; At = (Get-Date) }
                    $script:Mode = "unloading"
                    Toast $r.Message
                } elseif ($r -and $r.Refused) {
                    Toast $r.Message
                } else {
                    $left = 0
                    if ($r) { $left = [int]$r.Remaining }
                    Toast ("stopped some processes; " + $left + " still running")
                }
            }
            "build-plain" { Request-Build }
            "remove-model" {
                $at = Resolve-ConfirmModelIndex $c
                if ($at -lt 0) {
                    Toast "that model is gone"
                } else {
                    Remove-ModelByIndex $at
                    $back = ""
                    foreach ($df in @(Get-ModelFolders)) { if (-not $back) { $back = "$df" } }
                    if (@($script:Cat.models).Count -eq 0) {
                        if ($back) { Toast ("removed " + $c.Title + "; O scans " + $back + " to add it back") }
                        else { Toast ("removed " + $c.Title + "; O scans a folder to add it back") }
                    } else {
                        Toast ("removed " + $c.Title)
                    }
                }
            }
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
    if ($kc -eq "N" -or $kn -eq "Escape" -or $kn -eq "Backspace") { $script:Confirm = $null; return }
}

function Invoke-TabKey($k) {
    switch ($script:Tab) {
        "Models"       { return (Handle-ModelsKey $k) }
        "Build"        { return (Handle-BuildKey $k) }
        "Server"       { return (Handle-ServerKey $k) }
        "Architecture" { return (Handle-ArchKey $k) }
        "Heat Map"     { return (Handle-ExpertsKey $k) }
        "Logs"         { return (Handle-LogsKey $k) }
        "Settings"     { return (Handle-SettingsKey $k) }
        default        { return (Handle-DashboardKey $k) }
    }
}

function Handle-Key($k) {
    # Help is a modal list. It takes the key before everything else, including
    # Tab and Q, so only its own keys act while it is open.
    if ($script:HelpOpen) { Handle-HelpKey $k; return }
    # Tab is the one tab key and it always works. Anything open backs out first
    # by its own Esc path (a text box closes without applying), then the tab
    # moves. A page never changes under an overlay that is still open.
    if ($k.Key.ToString() -eq "Tab") {
        $guard = 0
        while ($guard -lt 12) {
            $open = ($script:Edit -or $script:Confirm -or $script:FlagEdit -or
                     $script:Picker -or $script:EnginePick -or $script:CorePick -or $script:Mode -ne "tab")
            if (-not $open) { break }
            $esc = New-Object System.ConsoleKeyInfo([char]27, [ConsoleKey]::Escape, $false, $false, $false)
            Handle-Key $esc
            $guard++
        }
        if ($script:Mode -eq "tab") {
            if (Is-Shift $k) { Step-Tab -1 } else { Step-Tab 1 }
        }
        return
    }
    if ($script:Edit) { Handle-InputKey $k; return }
    if ($script:Confirm) { Handle-ConfirmKey $k; return }
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    # Q is global outside a text box, a question and help.
    if ($kc -eq "Q" -and -not $script:FlagEdit) {
        Request-Quit
        return
    }
    # Help is one key from everywhere, including inside an edit page, but not
    # while a flag text box is open. It opens at the top of the list.
    if ($kc -eq "?" -and -not $script:FlagEdit) { $script:HelpOff = 0; $script:HelpOpen = $true; return }
    # A/D move between tabs on every page, the same as Tab and Shift+Tab. They
    # are never a page action. A page that has a sideways axis uses h/l, so the
    # meaning of a key never depends on the page. A text box, an overlay and the
    # flag editor take their own letters first.
    if ($script:Mode -eq "tab" -and -not $script:FlagEdit -and -not $script:Edit -and
        -not $script:EnginePick -and -not $script:CorePick -and -not $script:Picker -and
        -not $script:ArchPick -and -not $script:IsaPick) {
        if ($kc -eq "A" -or $kn -eq "LeftArrow") { Step-Tab -1; return }
        if ($kc -eq "D" -or $kn -eq "RightArrow") { Step-Tab 1; return }
    }
    # The projector picker is modal and can sit above the editor, so it takes the
    # keyboard before the page that opened it.
    if ($script:MmprojPick) { [void](Handle-MmprojListKey $k); return }
    if ($script:DraftPick) { [void](Handle-DraftListKey $k); return }
    # The page that is drawn owns the keys. A mode wins over a picker flag left
    # over from the tab page, and the stale flag is cleared, never kept hidden.
    if ($script:Mode -eq "tab") {
        # The engine list and the core picker are tab overlays; only a tab page
        # can hand them a key. The engine list is drawn first, so it wins.
        if ($script:ArchPick) { [void](Handle-ArchListKey $k); return }
        if ($script:IsaPick) { [void](Handle-IsaListKey $k); return }
        if ($script:EnginePick) { [void](Handle-EngineListKey $k); return }
        if ($script:CorePick) { Handle-CorePickKey $k; return }
    } else {
        if ($script:EnginePick -or $script:CorePick -or $script:ArchPick -or $script:IsaPick) {
            $script:EnginePick = $false
            $script:CorePick = $false
            $script:ArchPick = $false
            $script:IsaPick = $false
        }
        switch ($script:Mode) {
            "task"    { Handle-TaskKey $k; return }
            "unloading" {
                if ($k.Key.ToString() -eq "Escape" -or $k.Key.ToString() -eq "Backspace") {
                    $script:Mode = "tab"
                    Toast "still stopping; the Server page says when the card is free"
                }
                return
            }
            "editor"  { Handle-EditorKey $k; return }
            "preset"  { Handle-PresetKey $k; return }
            "presetedit" { Handle-PresetEditKey $k; return }
            "picker"  { Handle-PickerKey $k; return }
                "setup"   { Handle-SetupKey $k; return }
            "onboard" { Handle-OnboardKey $k; return }
            "context" { Handle-ContextKey $k; return }
        }
    }

    # Stop works from every page except Build, where X cleans the build folder.
    if ($kc -eq "X" -and $script:Tab -ne "Build") {
        # Never trust the 15-second cache here: a run can be a second old.
        $port = Get-ServerPortNow
        if ($port) { Request-Stop; return }
    }
    # A run that is still going, or one that just finished, is one key away from
    # every page. On Build a finished task never wins: B there starts a fresh
    # build, so the page's own ask is the answer once the task is done.
    if ($kc -eq "B" -and $script:Task -and -not ($script:Tab -eq "Build" -and $script:Task.Done)) {
        $script:Mode = "task"
        $script:TaskOff = 0
        $script:TaskFollow = $true
        return
    }

    # The page gets the first look: it owns its sideways axis and its own keys.
    $handled = Invoke-TabKey $k
    if ($handled) { return }

    # Not claimed: Backspace and Esc go back one level. A/D and the arrows do
    # nothing here; they never change the tab. Tab is the only tab key.
    if ($kn -eq "Backspace" -or $kn -eq "Escape") {
        if ($script:Tab -ne "Launchers") { $script:Tab = "Launchers"; return }
        Toast "q quits, ? shows every key"
        return
    }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return }
}
