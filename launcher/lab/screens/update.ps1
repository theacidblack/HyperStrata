# HyperStrata lab - engine sources and rollback.

function Get-UpdateLists {
    $now = Get-Date
    if (($now - $script:UpdAt).TotalSeconds -lt 2) { return @($script:UpdSrc, $script:UpdBak) }
    $script:UpdSrc = @(Get-ChildItem $Root -Directory | Where-Object { $_.Name -like "engine-*" -and (Test-Path (Join-Path $_.FullName "CMakeLists.txt")) })
    $script:UpdBak = @(Get-ChildItem $BackupDir -Filter "hyper-*.exe" -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending)
    $script:UpdAt = $now
    return @($script:UpdSrc, $script:UpdBak)
}

function Screen-Update($lay) {
    $lists = Get-UpdateLists
    $cands = @($lists[0])
    $backs = @($lists[1])
    if ($script:UpdSel -ge $cands.Count) { $script:UpdSel = [Math]::Max(0, $cands.Count - 1) }
    $body = New-Object System.Collections.ArrayList
    [void]$body.Add("")
    [void]$body.Add("  " + (Mute "Drop an unpacked engine source beside this folder as engine-<name>, then pick it here."))
    [void]$body.Add("")
    [void]$body.Add("  " + (CB $script:Accent "MIGRATE FROM AN OLD LAB"))
    [void]$body.Add("    " + (KC "M") + "  read an old engine folder and apply its model settings and packs")
    if ($script:MigrateReport) {
        [void]$body.Add("    " + (C $script:Ok $script:MigrateReport))
        $shown = 0
        foreach ($n in @($script:MigrateNotes)) {
            if ($shown -ge 2) { break }
            [void]$body.Add("      " + (Mute ("not here: " + $n)))
            $shown++
        }
    } else {
        [void]$body.Add("    " + (Mute "no migration yet"))
    }
    [void]$body.Add("")
    [void]$body.Add("  " + (CB $script:Accent "NEW SOURCES"))
    if ($cands.Count -eq 0) { [void]$body.Add("    " + (Mute "no engine-* folder found")) }
    $i = 0
    foreach ($c in $cands) {
        if ($body.Count -ge ($lay.Body - 10)) { break }
        if ($i -eq $script:UpdSel) {
            [void]$body.Add((Row-Sel ("  > " + $c.Name.PadRight(38) + "  " + $c.LastWriteTime.ToString("dd MMM HH:mm")) $lay.Inner))
        } else {
            [void]$body.Add("    " + (C $script:Text $c.Name.PadRight(38)) + "  " + (Mute $c.LastWriteTime.ToString("dd MMM HH:mm")))
        }
        $i++
    }
    [void]$body.Add("")
    [void]$body.Add("  " + (CB $script:Accent "BACKUPS"))
    if ($backs.Count -eq 0) { [void]$body.Add("    " + (Mute "no backup yet")) }
    $j = 0
    foreach ($bk in $backs) {
        if ($body.Count -ge $lay.Body) { break }
        [void]$body.Add("    " + (KC ("b" + ($j + 1))) + "  " + (C $script:Text $bk.Name.PadRight(34)) + "  " + (Mute $bk.LastWriteTime.ToString("dd MMM HH:mm")))
        $j++
    }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Hints @(@("w/s", "select"), @("enter", "build"), @("1-9", "roll back"), @("m", "migrate"), @("esc", "back")))
    return @{ Body = @($body); Hint = $hint; Title = "Update" }
}

function Handle-UpdateKey($k) {
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $lists = Get-UpdateLists
    $cands = @($lists[0])
    $backs = @($lists[1])
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:UpdSel -gt 0) { $script:UpdSel--; return $true }; return $false }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:UpdSel -lt $cands.Count - 1) { $script:UpdSel++ }; return $true }
    if ($kc -eq "M") {
        $script:Edit = @{ Prompt = "old engine or lab folder"; Value = (Split-Path -Parent $Root); Kind = "migrate"; Key = ""; Model = $null }
        return $true
    }
    if ($kc -match '^[1-9]$') {
        $idx = [int]$kc - 1
        if ($idx -lt $backs.Count) {
            $bk = $backs[$idx]
            $act = {
                New-Item -ItemType Directory -Path (Split-Path -Parent $EngineOut) -Force | Out-Null
                Copy-Item $bk.FullName $EngineOut -Force
                $script:Engine = $EngineOut
                Toast ("restored " + $bk.Name)
            }.GetNewClosure()
            $script:Confirm = @{ Text = ("restore " + $bk.Name + " as the engine?"); Yes = $act }
        }
        return $true
    }
    if ($kn -eq "Enter" -and $cands.Count -gt 0) {
        $src = $cands[$script:UpdSel].FullName
        $name = Split-Path $src -Leaf
        $act = {
            New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
            if (Test-Path $EngineOut) {
                $tag = Get-Date -Format "yyyyMMdd-HHmmss"
                Copy-Item $EngineOut (Join-Path $BackupDir ("hyper-" + $tag + ".exe")) -Force
            }
            Start-CmakeTask $src ("Building " + $name)
        }.GetNewClosure()
        $script:Confirm = @{ Text = ("build " + $name + " and replace the engine? the current binary is saved first"); Yes = $act }
        return $true
    }
    return $false
}
