# HyperStrata lab - import model settings from an older lab.

function Resolve-OldPath([string]$path) {
    if ([string]::IsNullOrWhiteSpace($path)) { return $null }
    try {
        $r = Resolve-Path -LiteralPath $path -ErrorAction Stop
        return $r.Path
    } catch { return $null }
}

function Find-OldLab([string]$path) {
    $base = Resolve-OldPath $path
    if (-not $base) { return $null }
    $dirs = @(
        $base,
        (Join-Path $base "hyper-lab"),
        (Join-Path $base "../hyper-lab"),
        (Join-Path $base "launcher"),
        (Join-Path $base "HyperStrata-data"),
        (Join-Path $base "PolyStrata-data"),
        (Join-Path $base "Strata-data"),
        (Join-Path $base "../HyperStrata-data"),
        (Join-Path $base "../PolyStrata-data")
    )
    foreach ($d in $dirs) {
        $f = Join-Path $d "models.json"
        if (Test-Path -LiteralPath $f) {
            return @{
                Dir = (Resolve-OldPath $d)
                Models = (Resolve-OldPath $f)
                Packs = (Join-Path $d "packs")
            }
        }
    }
    return $null
}

function Find-CurrentModel($cat, $old) {
    $all = @($cat.models)
    foreach ($m in $all) { if ($old.id -and $m.id -eq $old.id) { return $m } }
    foreach ($m in $all) { if ($old.name -and $m.name -eq $old.name) { return $m } }
    foreach ($m in $all) { if ($old.title -and $m.title -eq $old.title) { return $m } }
    if ($old.gguf) {
        $leaf = Split-Path -Leaf "$($old.gguf)"
        foreach ($m in $all) {
            if ($m.gguf -and (Split-Path -Leaf "$($m.gguf)") -eq $leaf) { return $m }
        }
    }
    return $null
}

function Merge-OldSettings($cat, $oldModels) {
    $matched = 0
    $notes = @()
    $fams = @{}
    $fields = @("gguf", "mmproj", "vision", "ctx", "threads", "batch", "window", "tail_skip",
                "swaps", "temp", "top_p", "top_k", "min_p", "presence", "extra",
                "ram_experts", "vram_reserve", "port", "family", "arch", "title", "source")
    foreach ($o in @($oldModels)) {
        $cur = Find-CurrentModel $cat $o
        if (-not $cur) {
            $name = "$($o.title)"
            if (-not $name) { $name = "$($o.name)" }
            if (-not $name) { $name = "$($o.id)" }
            $notes += $name
            continue
        }
        foreach ($k in $fields) {
            if ($o.PSObject.Properties.Name -contains $k -and $null -ne $o.$k) { $cur.$k = $o.$k }
        }
        if (-not $cur.kv) { $cur.kv = "q4_0" }
        $matched++
        if ($cur.family) { $fams["$($cur.family)"] = $true }
    }
    return @{ Matched = $matched; Notes = $notes; Families = @($fams.Keys) }
}

function Copy-OldPacks($old, $families, $cat) {
    $count = 0
    if (-not $old.Packs -or -not (Test-Path -LiteralPath $old.Packs)) { return 0 }
    $fams = @($families)
    $models = @()
    if ($cat) { $models = @($cat.models) }
    # An old pack is keyed by family; the lab now keys one pack per model. Seed
    # each catalog model of a matching family from that family's old pack, and
    # never overwrite a model pack that already exists.
    foreach ($m in $models) {
        if ($fams -notcontains "$($m.family)") { continue }
        $src = Join-Path $old.Packs "$($m.family)"
        if (-not (Test-Path -LiteralPath $src)) { continue }
        $dst = Get-ModelPack $m
        if (-not $dst) { continue }
        if (-not (Test-Path -LiteralPath $dst)) {
            New-Item -ItemType Directory -Path $dst -Force | Out-Null
            Copy-Item (Join-Path $src "*") $dst -Recurse -Force
            $count++
            continue
        }
        foreach ($name in @("tokenizer", "expert-profile.txt")) {
            $s = Join-Path $src $name
            $d = Join-Path $dst $name
            if ((Test-Path -LiteralPath $s) -and -not (Test-Path -LiteralPath $d)) {
                Copy-Item $s $d -Recurse -Force
                $count++
            }
        }
    }
    return $count
}

function Apply-Migration {
    $p = $script:MigratePlan
    if (-not $p) { return }
    New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
    if (Test-Path -LiteralPath $UserCatalog) {
        $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
        Copy-Item $UserCatalog (Join-Path $BackupDir ("models-" + $stamp + ".json")) -Force
    }
    Save-Catalog $p.Cat
    $packs = Copy-OldPacks $p.Old $p.Packs $p.Cat
    Reload-Catalog
    $msg = "" + $p.Result.Matched + " model settings from " + $p.Old.Dir
    if ($packs -gt 0) { $msg += "; " + $packs + " packs" }
    if ($p.Result.Notes.Count -gt 0) { $msg += "; " + $p.Result.Notes.Count + " old models not in this lab" }
    $script:MigrateReport = $msg
    $script:MigrateNotes = @($p.Result.Notes)
    $script:MigratePlan = $null
    Toast "migration done"
}

function Request-Migrate([string]$path) {
    $old = Find-OldLab $path
    if (-not $old) { Toast "no models.json found in that folder"; return }
    $oldModels = @(Read-JsonArray $old.Models)
    if ($oldModels.Count -eq 0) { Toast "that models.json is empty"; return }
    $clone = (ConvertTo-Json $script:Cat -Depth 10 | ConvertFrom-Json)
    if (-not $clone) { Toast "cannot copy the current catalog"; return }
    $result = Merge-OldSettings $clone $oldModels
    if ($result.Matched -eq 0) { Toast "no old model matches this lab"; return }
    $script:MigratePlan = @{ Cat = $clone; Old = $old; Result = $result; Packs = $result.Families }
    $act = { Apply-Migration }.GetNewClosure()
    $script:Confirm = @{ Text = ("import " + $result.Matched + " model settings from " + $old.Dir + "? current values are replaced"); Yes = $act }
}
