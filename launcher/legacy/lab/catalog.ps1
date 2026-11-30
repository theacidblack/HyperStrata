# HyperStrata lab - the model catalog: models.json, merge, save and repair.


# A model list is either a bare array or {"models":[...]}.
function ConvertFrom-CatalogJson($j) {
    if ($null -eq $j) { return @() }
    if ($j -is [System.Array]) { return @($j) }
    $names = @($j.PSObject.Properties.Name)
    if ($names -contains "models") { return @($j.models) }
    return @($j)
}


function Read-JsonArray($path) {    if (-not (Test-Path $path)) { return @() }
    try {
        $raw = Get-Content $path -Raw
        if ([string]::IsNullOrWhiteSpace($raw)) { return @() }
        $j = $raw | ConvertFrom-Json
        if ($null -eq $j) { return @() }
        if ($j.PSObject.Properties.Name -contains "models") { return @($j.models) }
        return @($j)
    } catch {
        return @()
    }
}


function Merge-Catalog($defaults, $user) {
    $byId = @{}
    foreach ($m in $defaults) { $byId[$m.id] = $m }
    foreach ($u in $user) {
        if ($byId.ContainsKey($u.id)) {
            $base = $byId[$u.id]
            foreach ($p in $u.PSObject.Properties) { $base | Add-Member -NotePropertyName $p.Name -NotePropertyValue $p.Value -Force }
            $byId[$u.id] = $base
        } else {
            $byId[$u.id] = $u
        }
    }
    $order = @()
    foreach ($m in $defaults) { if ($byId.ContainsKey($m.id)) { $order += $byId[$m.id]; [void]$byId.Remove($m.id) } }
    foreach ($k in $byId.Keys) { $order += $byId[$k] }
    return [ordered]@{ models = $order }
}


# A recovery or repair is said twice: one toast when it happens, and one
# lasting line on the Models page. A Write-Host here vanished behind the first
# frame, so the user was never told what the lab had changed.
function Add-RepairNote([string]$text) {
    if (-not $text) { return }
    $line = "$text".Replace("`r", " ").Replace("`n", " ").Trim()
    $line = [regex]::Replace($line, "\s+", " ")
    if (-not $line) { return }
    if ($null -eq $script:RepairNotes) { $script:RepairNotes = @() }
    if ($script:RepairNotes -notcontains $line) {
        $script:RepairNotes = @($script:RepairNotes) + $line
        if ($script:RepairNotes.Count -gt 6) { $script:RepairNotes = @($script:RepairNotes | Select-Object -Last 6) }
    }
    Toast $line
}


function Get-Catalog {
    # The shipped rows are presets, never models. A fresh lab starts with an
    # empty list: nothing appears until a file exists for it.
    $script:CatalogLoadFailed = $false
    if (-not (Test-Path $UserCatalog)) {
        Write-TextFileAtomic $UserCatalog '{"models":[]}'
        $script:FirstRun = $true
        return [ordered]@{ models = @() }
    }
    $state = Read-JsonFileState $UserCatalog
    $models = @()
    if ($state.Ok) {
        $models = @(ConvertFrom-CatalogJson $state.Json)
    } else {
        # Never load a damaged list as empty and then save over it. Keep the
        # damaged file aside, open the last good copy, and say so once.
        $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
        $bad = "$UserCatalog.bad-$stamp"
        try {
            Move-Item -LiteralPath $UserCatalog -Destination $bad -Force -ErrorAction Stop
            $note = "the model list was damaged (" + $state.Reason + "); the lab opened the last good copy. The damaged file is kept as " + (Split-Path -Leaf $bad)
        } catch {
            $script:CatalogLoadFailed = $true
            $note = "the model list was damaged (" + $state.Reason + ") and could not be moved aside; the lab will not overwrite it"
        }
        Add-RepairNote $note
        $bak = Read-JsonFileState ($UserCatalog + ".bak")
        if ($bak.Ok) { $models = @(ConvertFrom-CatalogJson $bak.Json) }
        else { $models = @() }
    }
    # A preset id with no file is a leftover seed from an older build. Drop it,
    # but keep a row the user made in the editor, which has its own id, and keep
    # every row with a file even when that drive is offline right now.
    $preset = @{}
    foreach ($t in @(Read-JsonArray $CatalogDefaults)) {
        if ($t.id) { $preset["$($t.id)".ToLowerInvariant()] = $true }
    }
    $keep = @($models | Where-Object { $_.gguf -or -not $preset.ContainsKey("$($_.id)".ToLowerInvariant()) })
    if ($keep.Count -ne $models.Count) {
        try {
            Write-TextFileAtomic $UserCatalog ([ordered]@{ models = @($keep) } | ConvertTo-Json -Depth 10)
        } catch {
            Add-RepairNote ("the model list could not be saved: " + $_.Exception.Message)
        }
    }
    # A row saved by an older lab can lack a flag this build offers, and a start
    # is then refused for a flag the row never had. Fill every row from its arch
    # template at load, so the in-memory list and the file agree from the first
    # frame. One write for the whole list, and never over a damaged file.
    $repaired = $false
    foreach ($m in @($keep)) {
        if (Normalize-ModelArgs $m) { $repaired = $true }
    }
    if ($repaired -and -not $script:CatalogLoadFailed) {
        try {
            Write-TextFileAtomic $UserCatalog ([ordered]@{ models = @($keep) } | ConvertTo-Json -Depth 10)
        } catch {
            Add-RepairNote ("the model list could not be saved: " + $_.Exception.Message)
        }
    }
    return [ordered]@{ models = @($keep) }
}


function Save-Catalog($cat) {
    # args is the launcher's whole configuration. It is written as it stands;
    # the legacy fields are derived display values and never overwrite it. Only
    # the two conflicting pairs and the MTP window are normalized, so the file
    # the engine is sent and the file on disk agree.
    if ($script:CatalogLoadFailed) { throw "the model list could not be read; the lab will not overwrite it" }
    foreach ($m in @($cat.models)) {
        $map = Convert-ArgsToMap $m
        if ($null -eq $map -or $map.Count -eq 0) { [void](Initialize-ModelArgs $m) }
        [void](Normalize-ModelArgs $m)
        Sync-ArgsToModelFields $m
    }
    $json = [ordered]@{ models = @($cat.models) } | ConvertTo-Json -Depth 10
    Write-TextFileAtomic $UserCatalog $json
}


# A launcher id is derived from the file's FULL path, lowercased, so two files
# with the same leaf name in different folders never share an id. A repeat of
# the same derived id gets a numeric suffix. The hash is stable across runs and
# reloads; the caller seeds $script:ModelIdReserved with the ids already taken.
function Get-UniqueModelId($base, $gguf) {
    $a = "$base"
    if (-not $a) { $a = "model" }
    $p = "$gguf"
    $h = ""
    try {
        $sha = [Security.Cryptography.SHA1]::Create()
        $bytes = $sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($p.ToLowerInvariant()))
        $h = (($bytes[0..3] | ForEach-Object { $_.ToString("x2") }) -join "")
    } catch {
        $h = ([Math]::Abs(($p.ToLowerInvariant()).GetHashCode())).ToString("x8")
    }
    $id = $a + "-" + $h
    $taken = $script:ModelIdReserved
    if ($null -eq $taken) {
        $taken = @{}
        if ($script:Cat) {
            foreach ($r in @($script:Cat.models)) { if ("$($r.id)") { $taken["$($r.id)".ToLowerInvariant()] = $true } }
        }
    }
    $try = $id
    $n = 2
    while ($taken.ContainsKey($try.ToLowerInvariant())) {
        $try = $id + "-" + $n
        $n++
    }
    return $try
}


# The packs root. Model packs live under it, one folder per model.
function Get-PacksRoot {
    $root = "$($script:Packs)"
    if (-not $root) { $root = "$Packs" }
    return $root
}


# A pack key is per model, not per family: two distills of one family can carry
# different vocabularies, pre-tokenizers or chat templates, and a replaced file
# must not reuse the pack built for the old one. The catalog id is sanitized to
# letters, digits, dash and underscore and stays stable across runs. A missing
# id falls back to the GGUF file stem, then the family, so a half-built row
# never crashes the launch path.
function Get-PackKey($m) {
    $raw = ""
    if ($m) { $raw = "$($m.id)" }
    if (-not $raw -and $m) {
        try { $raw = [IO.Path]::GetFileNameWithoutExtension("$($m.gguf)") } catch { $raw = "" }
    }
    if (-not $raw -and $m) { $raw = "$($m.family)" }
    if (-not $raw) { $raw = "model" }
    $key = [regex]::Replace($raw, '[^A-Za-z0-9_-]+', '_')
    $key = $key.Trim('_')
    if (-not $key) { $key = "model" }
    return $key
}


# The model's own pack folder: <packs>\<key>. Empty when no packs root exists.
function Get-ModelPack($m) {
    $root = Get-PacksRoot
    if (-not $root) { return "" }
    return (Join-Path $root (Get-PackKey $m))
}


# The profile file a run reads and the engine writes. The file need not exist:
# a missing profile is a normal first run, and the engine creates it on its
# first save. Returns "" only when there is no packs root at all, so a run
# config never names a file in nowhere.
function Get-ExpertProfilePath($m) {
    $pack = Get-ModelPack $m
    if (-not $pack) { return "" }
    return (Join-Path $pack "expert-profile.txt")
}


# The model's pack folder, created when possible. A folder that cannot be made
# is not a launch error: the engine writes the profile itself, and a read-only
# tree still runs the model with no profile. Returns the path either way.
function Initialize-ModelPack($m) {
    $pack = Get-ModelPack $m
    if (-not $pack) { return "" }
    try {
        if (-not (Test-Path -LiteralPath $pack)) {
            New-Item -ItemType Directory -Path $pack -Force -ErrorAction Stop | Out-Null
        }
    } catch { }
    return $pack
}


# One row per file the engine can actually run, using the arch from that file's
# own header. Presets are templates, never rows: nothing is listed until a file
# exists for it.
function Sync-CatalogFromFiles($files) {
    if (-not $script:Cat) { Reload-Catalog }
    $tpl = @(Read-JsonArray $CatalogDefaults)
    $byArch = @{}
    foreach ($t in $tpl) {
        $a = "$($t.arch)"
        if ($a -and -not $byArch.ContainsKey($a)) { $byArch[$a] = $t }
    }
    # Keep every row the user configured, even when its file is offline right
    # now: the Models page already shows it as not ready. Drop only a row the
    # user never configured (no file and a preset id) and an arch this engine
    # cannot run. The secondary loop file is not an arch the scan offers.
    $models = @($script:Cat.models | Where-Object {
        $rw = $_
        $hasFile = -not [string]::IsNullOrWhiteSpace("$($rw.gguf)")
        $presetId = $false
        $tplId = "$($rw.id)"
        foreach ($t in $tpl) { if ($tplId -and "$($t.id)" -eq $tplId) { $presetId = $true; break } }
        $archOk = (-not "$($rw.arch)") -or (Test-ScanArch "$($rw.arch)")
        ($hasFile -or -not $presetId) -and $archOk
    })
    $have = @{}
    $script:ModelIdReserved = @{}
    foreach ($m in $models) {
        if ($m.gguf) { $have["$($m.gguf)".ToLowerInvariant()] = $true }
        if ("$($m.id)") { $script:ModelIdReserved["$($m.id)".ToLowerInvariant()] = $true }
    }
    foreach ($f in @($files)) {
        $a = "$($f.Arch)"
        if (-not (Test-ScanArch $a)) { continue }
        $tplm = $null
        if ($byArch.ContainsKey($a)) { $tplm = $byArch[$a] }
        else {
            $famWanted = Get-ArchFamily $a
            if (-not $famWanted) { $famWanted = "$((@(Get-ArchTable))[0].Family)" }
            $tplm = @($tpl | Where-Object { $_.family -eq $famWanted })[0]
            if (-not $tplm) { $tplm = $tpl[0] }
        }
        if (-not $tplm) { continue }
        $key = "$($f.Path)".ToLowerInvariant()
        if ($have.ContainsKey($key)) { continue }
        $m = $tplm.PSObject.Copy()
        $leaf = [IO.Path]::GetFileNameWithoutExtension($f.Name)
        $m.id = Get-UniqueModelId $a "$($f.Path)"
        $script:ModelIdReserved["$($m.id)".ToLowerInvariant()] = $true
        $m.name = $leaf
        $m.title = $leaf
        $m.family = Get-ArchFamily $a
        if (-not "$($m.family)") { $m.family = "$((@(Get-ArchTable))[0].Family)" }
        $m.arch = $a
        $dp = Get-DefaultPreset "$($m.family)"
        if ($dp) { Apply-Preset $m $dp }
        $m.gguf = $f.Path
        $m.mmproj = "$($f.Mmproj)"
        $m.vision = $false
        $m | Add-Member -NotePropertyName variant -NotePropertyValue "text" -Force
        # A discovered file becomes a complete text launcher: args built from
        # the arch template, the preset fields laid over it, and any legacy
        # extra folded in, so the row is runnable without a second pass.
        # Pictures stay off until the user turns them on; the paired projector
        # stays on the row, ready for that choice.
        if (-not (Initialize-ModelArgs $m)) { Sync-ModelFieldsToArgs $m }
        $models += $m
        $have[$key] = $true
    }
    $script:ModelIdReserved = $null
    return @($models)
}


function Reload-Catalog {
    $cat = Get-Catalog
    # One row per launcher id. Two launchers (text and pictures) share a GGUF on
    # purpose, so the id, not the file path, decides whether a row is a
    # duplicate. The header, not the stored string, says which architecture it
    # is: an older scan could leave a refused loop row on the official file.
    $seen = @{}
    $warned = @{}
    $keep = @()
    $changed = $false
    $script:ModelIdReserved = @{}
    foreach ($m in @($cat.models)) {
        if ("$($m.id)") { $script:ModelIdReserved["$($m.id)".ToLowerInvariant()] = $true }
    }
    foreach ($m in @($cat.models)) {
        $g = "$($m.gguf)"
        $gl = $g.ToLowerInvariant()
        $h = ""
        if ($g -and (Test-Path -LiteralPath $g)) {
            try { $h = "$((Read-GgufMeta $g).Arch)" } catch { $h = "" }
        }
        # Only a file whose own header names a refused arch is dropped. A path
        # that merely contains a folder named "Mainline" is a normal model.
        $drop = $false
        $why = ""
        if (Test-ArchRefused $h) {
            $drop = $true
            $why = "the file's header says " + $h + " (" + (Get-ArchRefusedNote $h) + "), which this engine does not run"
        } elseif (-not $h -and (Test-ArchRefused "$($m.arch)")) {
            $drop = $true
            $why = "the file is not a readable GGUF and the launcher says " + "$($m.arch)" + " (" + (Get-ArchRefusedNote "$($m.arch)") + "), which this engine does not run"
        }
        if ($drop) {
            $changed = $true
            Add-RepairNote ((Split-Path -Leaf $g) + ": " + $why + "; the row was removed")
            continue
        }
        # Duplicates are never deleted silently. Same id and same file keeps one
        # row; a different file under the same id gets a fresh unique id.
        $idk = "$($m.id)".ToLowerInvariant()
        if (-not $idk -and $g) {
            $m.id = Get-UniqueModelId "$($m.arch)" $g
            $script:ModelIdReserved["$($m.id)".ToLowerInvariant()] = $true
            $idk = "$($m.id)".ToLowerInvariant()
            $changed = $true
        }
        if ($idk -and $seen.ContainsKey($idk)) {
            if ("$($seen[$idk])" -eq $gl) {
                if (-not $warned.ContainsKey($idk)) {
                    $warned[$idk] = $true
                    Add-RepairNote ("two launchers have the same id " + "$($m.id)" + "; the lab kept one. Remove the other on the Models page.")
                }
                $changed = $true
                continue
            }
            $old = "$($m.id)"
            $m.id = Get-UniqueModelId "$($m.arch)" $g
            $script:ModelIdReserved["$($m.id)".ToLowerInvariant()] = $true
            $idk = "$($m.id)".ToLowerInvariant()
            $changed = $true
            Add-RepairNote ("two launchers had the same id " + $old + " but different files; the second was renamed " + "$($m.id)" + ". Both were kept.")
        }
        if ($idk) { $seen[$idk] = $gl }
        if ($h -and "$($m.arch)" -ne $h) { $m.arch = $h; $changed = $true }
        if ($h) {
            $fam = Get-FamilyForArch $h
            if ($fam -and "$($m.family)" -ne $fam) { $m.family = $fam; $changed = $true }
        }
        # An old row with no args becomes a complete launcher here, once, and
        # the file is saved once at the end. A row with no runnable arch keeps
        # no args and is reported not ready by Get-ModelProblem.
        $map = Convert-ArgsToMap $m
        if ($null -eq $map -or $map.Count -eq 0) {
            if (Initialize-ModelArgs $m) { $changed = $true }
            $map = Convert-ArgsToMap $m
        }
        # A saved KV the engine refuses must not fail at load, so the arch table's
        # list is authoritative for every family.
        $kvs = @(Get-KvFormats $m)
        $kv = ""
        if ($null -ne $map -and $map.Contains("--kv")) { $kv = "$($map["--kv"])" }
        if (-not $kv) { $kv = "$($m.kv)" }
        if ($kv -and ($kvs -notcontains $kv)) {
            if ($null -ne $map) { $map["--kv"] = $kvs[0]; Set-ModelArgs $m $map }
            $m.kv = $kvs[0]
            $changed = $true
            Add-RepairNote ($m.title + ": kv " + $kv + " is not supported for " + "$($m.arch)" + "; set to " + $kvs[0])
        }
        # A row still on the old shipped preset moves to the new per-arch preset
        # once. A row the user renamed keeps its own values.
        if ("$($m.preset)" -eq "Balanced 131k") {
            $dp = Get-DefaultPreset "$($m.family)"
            if ($dp -and "$($dp.name)" -ne "$($m.preset)") {
                Apply-Preset $m $dp
                $changed = $true
            }
        }
        if (Normalize-ModelArgs $m) { $changed = $true }
        $keep += $m
    }
    # One launcher per model. An older lab made a second "-vision" row; fold it
    # back here. The projector stays on the row and V turns pictures on and off,
    # so the user never picks between two launchers of one file.
    $folded = New-Object System.Collections.ArrayList
    $baseIds = @{}
    foreach ($m in @($keep)) {
        $pics = ("$($m.variant)" -eq "vision") -or ("$($m.id)" -like "*-vision")
        if ($pics) { continue }
        $baseIds["$($m.id)".ToLowerInvariant()] = $true
        [void]$folded.Add($m)
    }
    foreach ($m in @($keep)) {
        $pics = ("$($m.variant)" -eq "vision") -or ("$($m.id)" -like "*-vision")
        if (-not $pics) { continue }
        $base = "$($m.id)" -replace '-vision$', ''
        $bk = $base.ToLowerInvariant()
        if ($baseIds.ContainsKey($bk)) {
            foreach ($b in @($folded)) {
                if ("$($b.id)" -eq $base -and -not "$($b.mmproj)" -and "$($m.mmproj)") {
                    Set-RowField $b "mmproj" "$($m.mmproj)"
                }
            }
            $changed = $true
            continue
        }
        Set-RowField $m "id" $base
        Set-RowField $m "variant" "text"
        Set-RowField $m "vision" $false
        Set-RowField $m "title" ("$($m.title)" -replace ' pictures$', '')
        Set-RowField $m "name" ("$($m.name)" -replace ' pictures$', '')
        $baseIds[$bk] = $true
        [void]$folded.Add($m)
        $changed = $true
    }
    $keep = @($folded)
    $script:ModelIdReserved = $null
    if ($changed) { $cat.models = @($keep); Save-Catalog $cat }
    $script:Cat = $cat
    $script:CapsFor = $null
    $script:CapsNow = $null
    $script:ArgsMapFor = $null
    $script:ArgsMapNow = $null
    $script:FlagValFor = $null
    $script:FlagValNow = @{}
    $script:FlagAvFor = $null
    $script:FlagAvNow = @{}
    $script:ReadyAt = [datetime]::MinValue
}

# Remove one engine flag from a launcher's args map. The key stays with a blank
# (or "off" for a switch) so Repair-ModelArgs never fills the rejected value
# back in. Returns true when the flag was present.
function Remove-ModelFlag($m, [string]$flag) {
    if (-not $m -or -not $flag) { return $false }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map -or -not $map.Contains($flag)) { return $false }
    $row = Get-FlagRowByName $flag
    if ($row -and "$($row.Kind)" -eq "switch") { $map[$flag] = "off" }
    else { $map[$flag] = "" }
    Set-ModelArgs $m $map
    return $true
}


# The server writes <run config>.gate.json when the engine named a flag it will
# not take. Apply that note to the launcher, save once, and delete the note, so
# the next start does not carry the flag again. Returns the number of launchers
# changed.
function Apply-GateResults {
    $dir = Join-Path $LabHome "run"
    if (-not (Test-Path -LiteralPath $dir)) { return 0 }
    $files = @(Get-ChildItem -LiteralPath $dir -Filter *.gate.json -File -ErrorAction SilentlyContinue)
    if ($files.Count -eq 0) { return 0 }
    if (-not $script:Cat) { Reload-Catalog }
    $changedRows = 0
    $notes = @()
    $done = @()
    foreach ($f in $files) {
        $data = $null
        try { $data = Get-Content -LiteralPath $f.FullName -Raw | ConvertFrom-Json } catch { $data = $null }
        $applied = $false
        if ($data) {
            $id = "$($data.launcher_id)"
            if (-not $id) { $id = "$($data.config)" -replace '\.json$', '' }
            $m = $null
            foreach ($x in @($script:Cat.models)) { if ("$($x.id)" -eq $id) { $m = $x; break } }
            if ($m) {
                $rowChanged = $false
                foreach ($flag in @($data.removed)) {
                    if (Remove-ModelFlag $m "$flag") {
                        $rowChanged = $true
                        $notes += ("$flag from " + "$($m.title)")
                    }
                }
                if ($rowChanged) {
                    [void](Normalize-ModelArgs $m)
                    $changedRows++
                }
                $applied = $true
            }
        }
        if ($applied) {
            $done += $f
        } else {
            # A note with no launcher is kept, under a name the next poll does
            # not pick up: deleting it would lose the removal.
            $orphan = $f.FullName -replace '\.gate\.json$', '.gate.orphan.json'
            try {
                Move-Item -LiteralPath $f.FullName -Destination $orphan -Force -ErrorAction Stop
                Add-RepairNote ("a flag note for " + [System.IO.Path]::GetFileName($orphan) + " has no launcher; kept")
            } catch { }
        }
    }
    if ($changedRows -gt 0) {
        Save-Catalog $script:Cat
        $uniq = @($notes | Select-Object -Unique)
        Toast ("the engine rejected " + ($uniq -join '; ') + "; removed from the launcher")
    }
    foreach ($f in $done) { Remove-Item -LiteralPath $f.FullName -Force -ErrorAction SilentlyContinue }
    return $changedRows
}
