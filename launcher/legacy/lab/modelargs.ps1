# HyperStrata lab - the per-model args map, launcher rows and MTP policy.


function Convert-ArgValue($v) {
    if ($null -eq $v) { return "" }
    if ($v -is [bool]) { if ($v) { return "on" } else { return "off" } }
    return "$v"
}


function Set-ModelArgs($m, $map) {
    if ($m -is [System.Collections.IDictionary]) { $m["args"] = $map }
    else { $m | Add-Member -NotePropertyName args -NotePropertyValue $map -Force }
    # Keep the one-frame map cache pointing at the object the row now holds.
    if ([object]::ReferenceEquals($script:ArgsMapFor, $m)) { $script:ArgsMapNow = $map }
    # A write invalidates the render caches for this row.
    if ([object]::ReferenceEquals($script:FlagValFor, $m)) { $script:FlagValNow = @{} }
    if ([object]::ReferenceEquals($script:FlagAvFor, $m)) { $script:FlagAvNow = @{} }
}

# The editor reads the args map once for every flag row, and the map was rebuilt
# on every read: about 100 ms a frame on the editor screen. One map per model
# object is enough; Set-ModelArgs keeps it current and a new row object (a
# reload) misses the reference check and rebuilds.
$script:ArgsMapFor = $null
$script:ArgsMapNow = $null


# A row's args may come from presets (an ordered map) or from a saved catalog
# (a JSON object). One ordered copy makes both shapes safe to read and write.
function Convert-ArgsToMap($m) {
    if ($null -ne $m -and [object]::ReferenceEquals($script:ArgsMapFor, $m)) { return $script:ArgsMapNow }
    $raw = $null
    if ($m -is [System.Collections.IDictionary]) {
        if ($m.Contains("args")) { $raw = $m["args"] }
    } else {
        $raw = $m.args
    }
    if ($null -eq $raw) { return $null }
    $o = [ordered]@{}
    if ($raw -is [System.Collections.IDictionary]) {
        foreach ($k in $raw.Keys) { $o["$k"] = Convert-ArgValue $raw[$k] }
    } else {
        foreach ($p in $raw.PSObject.Properties) { $o["$($p.Name)"] = Convert-ArgValue $p.Value }
    }
    $script:ArgsMapFor = $m
    $script:ArgsMapNow = $o
    return $o
}


function Get-RowField($r, [string]$name) {
    if ($null -eq $r) { return $null }
    if ($r -is [System.Collections.IDictionary]) {
        if ($r.Contains($name)) { return $r[$name] }
        return $null
    }
    $p = $r.PSObject.Properties[$name]
    if ($p) { return $p.Value }
    return $null
}


function Set-RowField($r, [string]$name, $value) {
    if ($null -eq $r) { return }
    if ($r -is [System.Collections.IDictionary]) { $r[$name] = $value }
    else { $r | Add-Member -NotePropertyName $name -NotePropertyValue $value -Force }
    if ([object]::ReferenceEquals($script:FlagValFor, $r)) { $script:FlagValNow = @{} }
    if ([object]::ReferenceEquals($script:FlagAvFor, $r)) { $script:FlagAvNow = @{} }
}


# The legacy display field each engine flag mirrors. args is the value store; a
# field is refreshed FROM args by Sync-ArgsToModelFields, never the other way,
# so a stale field can never revert an args edit on save.
$script:ArgFieldPairs = [ordered]@{
    "--max-context" = "ctx"; "--kv" = "kv"; "--threads" = "threads"
    "--prompt-batch" = "batch"; "--window" = "window"; "--tail-skip" = "tail_skip"
    "--expert-swaps" = "swaps"; "--ram-experts-mib" = "ram_experts"
    "--vram-reserve-mib" = "vram_reserve"; "--temperature" = "temp"
    "--top-p" = "top_p"; "--top-k" = "top_k"; "--min-p" = "min_p"
    "--lookup" = "lookup"; "--draft-vocab" = "draft_vocab"
    "--draft-model" = "draft_model"; "--batch-mtp" = "batch_mtp"
    "--stage-mib" = "stage_mib"; "--stage-ahead" = "stage_ahead"
    "--stage-read-mib" = "stage_read_mib"; "--cpu-share" = "cpu_share"
}


function Get-ModelArgValue($m, $name) {
    if (-not $name) { return "" }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map -or -not $map.Contains($name)) { return "" }
    return "$($map[$name])"
}


function Sync-ArgsToModelFields($m) {
    if (-not $m) { return }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map) { return }
    foreach ($k in $script:ArgFieldPairs.Keys) {
        if (-not $map.Contains($k)) { continue }
        Set-RowField $m $script:ArgFieldPairs[$k] "$($map[$k])"
    }
    if ($map.Contains("--no-draft")) {
        $nd = "$($map["--no-draft"])"
        if ($nd -eq "on") { Set-RowField $m "draft" $false }
        elseif ($nd -eq "off") { Set-RowField $m "draft" $true }
    }
    if ($map.Contains("--kv-whole")) {
        if ("$($map["--kv-whole"])" -eq "on") { Set-RowField $m "kv_whole" $true }
        else { Set-RowField $m "kv_whole" $false }
    }
    if ($map.Contains("--kv-rotate")) {
        if ("$($map["--kv-rotate"])" -eq "on") { Set-RowField $m "kv_rotate" $true }
        else { Set-RowField $m "kv_rotate" $false }
    }
}


function Set-ModelArgValue($m, $name, $value) {
    if (-not $m -or -not $name) { return }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map) { $map = [ordered]@{} }
    $map[$name] = "$value"
    Set-ModelArgs $m $map
    # A switch keeps its boolean twin in step, so a reload reads the same value.
    if ($name -eq "--kv-whole") {
        if ("$value" -eq "on") { Set-RowField $m "kv_whole" $true }
        else { Set-RowField $m "kv_whole" $false }
    }
    if ($name -eq "--kv-rotate") {
        if ("$value" -eq "on") { Set-RowField $m "kv_rotate" $true }
        else { Set-RowField $m "kv_rotate" $false }
    }
    if ($script:ArgFieldPairs.Contains($name)) { Set-RowField $m $script:ArgFieldPairs[$name] "$value" }
    if ($name -eq "--no-draft") {
        if ("$value" -eq "on") { Set-RowField $m "draft" $false }
        elseif ("$value" -eq "off") { Set-RowField $m "draft" $true }
    }
}


# Move the registry tokens in a row's free-text extra into its args map. A
# token the registry does not know, with its value, stays in extra. Returns the
# text extra should now hold. The map is changed in place.
function Merge-ExtraToArgs($m, $map) {
    $extra = "$(Get-RowField $m "extra")"
    if (-not $extra.Trim()) { return $extra }
    $tokens = @($extra.Trim() -split '\s+' | Where-Object { $_ })
    $keepExtra = New-Object System.Collections.ArrayList
    $i = 0
    while ($i -lt $tokens.Count) {
        $t = "$($tokens[$i])"
        if (-not $t.StartsWith("--")) { [void]$keepExtra.Add($t); $i++; continue }
        $name = $t
        $inline = ""
        if ($t.Contains("=")) {
            $name = $t.Substring(0, $t.IndexOf("="))
            $inline = $t.Substring($t.IndexOf("=") + 1)
        }
        $row = Get-FlagRowByName $name
        $known = ($row -and -not ($row.Env -or $row.Test -or $row.Src) -and (Test-FlagArch $row $m))
        if (-not $known) {
            [void]$keepExtra.Add($t)
            $i++
            if (-not $t.Contains("=") -and $i -lt $tokens.Count -and -not "$($tokens[$i])".StartsWith("--")) {
                [void]$keepExtra.Add("$($tokens[$i])"); $i++
            }
            continue
        }
        if ("$($row.Kind)" -eq "switch") {
            $map[$name] = "on"
            $i++
            continue
        }
        $val = ""
        if ($inline -ne "") { $val = $inline; $i++ }
        elseif (($i + 1) -lt $tokens.Count -and -not "$($tokens[$i + 1])".StartsWith("--")) { $val = "$($tokens[$i + 1])"; $i += 2 }
        else { $i++ }
        $map[$name] = $val
    }
    return (($keepExtra) -join " ")
}


# Build a complete launcher from an old row: the arch template, then the legacy
# fields the row already carries, then the registry tokens in its free-text
# extra. Tokens the registry does not know stay in extra untouched. A row with
# no runnable arch is left alone and reports not ready, rather than being given
# a generic flag set. Returns true when args was created.
# One reading for a row field that may be a boolean or the word a JSON round
# trip leaves behind.
function Test-RowOn($v) {
    if ($null -eq $v) { return $false }
    if ($v -is [bool]) { return $v }
    $s = "$v".Trim().ToLowerInvariant()
    return ($s -eq "on" -or $s -eq "true" -or $s -eq "1" -or $s -eq "yes")
}


# The model file decides the draft block and the picture path. A family preset
# may propose MTP or pictures, but a file without the nextn block has no MTP,
# and a file with no paired projector has no pictures. Known is false when the
# file cannot be read; then every choice is left as it is.
function Apply-ModelCaps($m, $map) {
    if (-not $m -or $null -eq $map) { return $false }
    $caps = Get-ModelCaps $m
    if (-not $caps.Known) { return $false }
    $changed = $false
    $dm = ""
    if ($map.Contains("--draft-model")) { $dm = "$($map["--draft-model"])" }
    if ($caps.Mtp -or $dm) {
        if ("$($map["--no-draft"])" -ne "off") { $map["--no-draft"] = "off"; $changed = $true }
        if (-not $dm -and (-not $map.Contains("--draft-vocab") -or "$($map["--draft-vocab"])" -eq "")) {
            $map["--draft-vocab"] = "131072"; $changed = $true
        }
        # Recommended MTP decode. A window, lookup or blank value the row
        # already carries stays: a blank means the flag was removed on purpose
        # (the engine refused it), and refilling it would loop.
        if (-not $map.Contains("--window")) {
            $map["--window"] = "4"; $changed = $true   # tuned 2026-12-11: 8-row window corrupt on RTS prompt
        }
        if (-not $map.Contains("--lookup")) {
            $map["--lookup"] = "8"; $changed = $true
        }
    } else {
        if ("$($map["--no-draft"])" -ne "on") { $map["--no-draft"] = "on"; $changed = $true }
        # Window and lookup stay as the row has them: a file with no draft block
        # still guesses from repeats, so --window 8 + --lookup 3 is a valid arm.
        if ($map.Contains("--draft-vocab") -and "$($map["--draft-vocab"])" -ne "") {
            $map["--draft-vocab"] = ""; $changed = $true
        }
        if ($map.Contains("--batch-mtp") -and "$($map["--batch-mtp"])" -ne "off") {
            $map["--batch-mtp"] = "off"; $changed = $true
        }
    }
    # MTP and a draft head are separate: a model with its own nextn block keeps
    # it, and a separate draft head is only for a model with no block of its own.
    if ($map.Contains("--draft-model") -and "$($map["--draft-model"])" -ne "") {
        if ($caps.Mtp -or -not $caps.DraftFile) { $map["--draft-model"] = ""; $changed = $true }
    }
    # Pictures need both a family path and a projector file on disk.
    if (-not $caps.VisionArch) {
        if (Test-RowOn (Get-RowField $m "vision")) { Set-RowField $m "vision" $false; $changed = $true }
        if ("$(Get-RowField $m "mmproj")") { Set-RowField $m "mmproj" ""; $changed = $true }
    } elseif ((Test-RowOn (Get-RowField $m "vision")) -and -not $caps.Mmproj) {
        Set-RowField $m "vision" $false
        $changed = $true
    }
    return $changed
}


# One place that turns pictures on or off. Turning them on stores the projector
# the discovery found, so the run config can write the vision section.
function Set-ModelVision($m, [bool]$on) {
    if (-not $m) { return @{ Ok = $false; Why = "no model" } }
    $caps = Get-ModelCaps $m
    if ($on) {
        if (-not $caps.VisionArch) { return @{ Ok = $false; Why = $caps.VisionWhy } }
        if (-not $caps.Mmproj) { return @{ Ok = $false; Why = $caps.VisionWhy } }
        if (-not "$(Get-RowField $m "mmproj")") { Set-RowField $m "mmproj" $caps.Mmproj }
    }
    Set-RowField $m "vision" $on
    return @{ Ok = $true; Why = "" }
}


function Initialize-ModelArgs($m) {
    if (-not $m) { return $false }
    $existing = Convert-ArgsToMap $m
    if ($null -ne $existing -and $existing.Count -gt 0) { return $false }
    $arch = "$(Get-RowField $m "arch")"
    if (-not $arch) { $arch = "$(Get-RowField $m "family")" }
    if (-not (Test-ScanArch $arch)) { return $false }
    $map = New-ModelFlags $arch
    if ($null -eq $map) { return $false }
    # The old fields are the only values such a row has. A blank field means
    # "engine default", so it does not blank a template value.
    foreach ($k in $script:ArgFieldPairs.Keys) {
        $v = Get-RowField $m $script:ArgFieldPairs[$k]
        if ($null -eq $v) { continue }
        if ("$v" -eq "") { continue }
        $map[$k] = Convert-ArgValue $v
    }
    $draft = Get-RowField $m "draft"
    if ($null -ne $draft) {
        $isDraft = $false
        if ($draft -is [bool]) { $isDraft = [bool]$draft }
        else { $isDraft = ("$draft" -eq "true" -or "$draft" -eq "1" -or "$draft" -eq "on") }
        if ($isDraft) { $map["--no-draft"] = "off" } else { $map["--no-draft"] = "on" }
    }
    $kvWhole = Get-RowField $m "kv_whole"
    if ($null -ne $kvWhole) {
        if (Test-RowOn $kvWhole) { $map["--kv-whole"] = "on" } else { $map["--kv-whole"] = "off" }
    }
    $kvRotate = Get-RowField $m "kv_rotate"
    if ($null -ne $kvRotate) {
        if (Test-RowOn $kvRotate) { $map["--kv-rotate"] = "on" } else { $map["--kv-rotate"] = "off" }
    }
    # Free-text extra: a registry token moves into args; anything else stays.
    Set-RowField $m "extra" (Merge-ExtraToArgs $m $map)
    [void](Apply-ModelCaps $m $map)
    Set-ModelArgs $m $map
    return $true
}


# A saved launcher can lose flags (an older lab, a partial save) or keep a flag
# this arch does not take. Fill every flag the arch offers from the arch
# template, keep every value the row already has, and drop a known flag that
# does not apply. Returns true when the map changed.
function Repair-ModelArgs($m) {
    if (-not $m) { return $false }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map) { return $false }
    $arch = "$(Get-RowField $m "arch")"
    if (-not $arch) { $arch = Get-FlagArch $m }
    if (-not $arch -or -not (Test-ScanArch $arch)) { return $false }
    $base = New-ModelFlags $arch
    if ($null -eq $base) { return $false }
    $changed = $false
    foreach ($k in @($base.Keys)) {
        if (-not $map.Contains($k)) { $map[$k] = "$($base[$k])"; $changed = $true }
    }
    foreach ($r in @(Get-FlagAll)) {
        if ($r.Env -or $r.Test -or $r.Src) { continue }
        $name = "$($r.Name)"
        if (-not $map.Contains($name)) { continue }
        if (-not (Test-FlagArch $r $m)) { $map.Remove($name); $changed = $true }
    }
    # The CPU pin is a Settings choice, never a launcher flag. An older row that
    # still carries one drops it; New-RunConfig appends the current Settings pin.
    foreach ($k in @("--cpu-cores", "--cpu-threads")) {
        if ($map.Contains($k)) { $map.Remove($k); $changed = $true }
    }
    if (Apply-ModelCaps $m $map) { $changed = $true }
    # The map is authoritative; refresh the KV-whole display twin on every load
    # so an older row that only carries the arg still shows the value it runs.
    if ($map.Contains("--kv-whole")) {
        if ("$($map["--kv-whole"])" -eq "on") { Set-RowField $m "kv_whole" $true }
        else { Set-RowField $m "kv_whole" $false }
    }
    if ($map.Contains("--kv-rotate")) {
        if ("$($map["--kv-rotate"])" -eq "on") { Set-RowField $m "kv_rotate" $true }
        else { Set-RowField $m "kv_rotate" $false }
    }
    if ($changed) { Set-ModelArgs $m $map }
    return $changed
}


# One of each conflicting pair is ever emitted. slots beats batch and
# skip-weight beats tail-skip because the parser order is not recorded. The
# window is the row's own value, with or without a draft block. Returns true
# when a value changed.
function Normalize-ModelArgs($m) {
    if (-not $m) { return $false }
    $changed = Repair-ModelArgs $m
    $map = Convert-ArgsToMap $m
    if ($null -eq $map) { return $changed }
    $slots = ""
    if ($map.Contains("--slots")) { $slots = "$($map["--slots"])" }
    if ($slots -ne "") {
        if ($map.Contains("--batch") -and "$($map["--batch"])" -ne "") { $map["--batch"] = ""; $changed = $true }
    }
    $sw = ""
    if ($map.Contains("--skip-weight")) { $sw = "$($map["--skip-weight"])" }
    if ($sw -ne "") {
        if ($map.Contains("--tail-skip") -and "$($map["--tail-skip"])" -ne "") { $map["--tail-skip"] = ""; $changed = $true }
    }
    if ($changed) { Set-ModelArgs $m $map }
    return $changed
}


# Every flag this arch can use, in the registry's own order, with its value.
# The arch template wins where it names a value; the table is the fallback. A
# blank value is written to args (so the launcher is complete) but never sent
# to the engine. --threads stays "auto" here and is resolved at run time.
function New-ModelFlags([string]$arch) {
    $orig = "$arch"
    # The arch table picks the engine arch the flag rows are matched against.
    $flagArch = Get-ArchFlagName $orig
    if (-not $flagArch) { $flagArch = $orig }
    $row = Get-ArchRow $orig
    $tpl = Get-ArchTemplate $arch
    $tf = @{}
    if ($tpl -and $tpl.fields) {
        foreach ($p in $tpl.fields.PSObject.Properties) { $tf["$($p.Name)"] = $p.Value }
    }
    $val = @{
        "--max-context" = "131072"; "--kv" = "q4_0"; "--kv-whole" = "off"
        "--kv-rotate" = "off"
        "--threads" = "auto"; "--expert-swaps" = "64"; "--ram-experts-mib" = ""
        # No fixed reserve and no fixed swap: a new launcher leaves both to the
        # engine, which sizes them from the card. A template that names them
        # overrides these blanks.
        "--lock-experts" = "off"; "--no-gpu-experts" = "off"; "--vram-reserve-mib" = ""
        "--vram-pool" = "off"; "--layer-split" = "auto"; "--any-node" = "off"
        "--prompt-batch" = "1024"; "--stage-mib" = ""; "--stage-ahead" = ""
        "--stage-read-mib" = ""; "--cpu-share" = ""; "--phase-swap" = ""
        "--window" = "8"; "--lookup" = "8"; "--no-draft" = "off"
        "--draft-model" = ""; "--draft-vocab" = "131072"; "--no-graphs" = "off"
        "--batch" = "0"; "--slots" = ""; "--batch-mtp" = "off"; "--eos-ids" = ""
        "--prompt-cache" = "6"; "--prompt-cache-every" = "2048"
        "--conversation-cache-mib" = "0"; "--conversation-cache-slots" = "4"
        "--conversation-cache-min-tokens" = "1024"; "--conversation-cache-min-free-mib" = "2560"
        "--pinned-session" = ""; "--tail-skip" = "0"; "--skip-weight" = ""
        "--cache-bias" = "0"; "--attn-requant" = ""; "--loop-bf16" = "off"
        "--temperature" = ""; "--top-k" = ""; "--top-p" = ""; "--min-p" = ""
    }
    # The per-arch decode defaults are fields on the arch row.
    if ($row) {
        $val["--ram-experts-mib"] = "$($row.RamExperts)"
        $val["--tail-skip"] = "$($row.TailSkip)"
        $val["--window"] = "$($row.Window)"
        $val["--lookup"] = "$($row.Lookup)"
        if ("$($row.AttnRequant)") { $val["--attn-requant"] = "$($row.AttnRequant)" }
        if ("$($row.LoopBf16)") { $val["--loop-bf16"] = "$($row.LoopBf16)" }
    }
    # Cache bias and draft (MTP) are arch facts, so the table owns them.
    if ($row) {
        if ($row.CacheBias) { $val["--cache-bias"] = "0" }
        if ($row.Mtp) {
            $val["--no-draft"] = "off"
            $val["--draft-vocab"] = "131072"
        } else {
            $val["--no-draft"] = "on"
            $val["--draft-vocab"] = ""
        }
    }
    # A template field is the preset's field name, not the flag's.
    $fieldMap = @{
        ctx = "--max-context"; kv = "--kv"; threads = "--threads"; swaps = "--expert-swaps"
        ram_experts = "--ram-experts-mib"; vram_reserve = "--vram-reserve-mib"
        kv_whole = "--kv-whole"; kv_rotate = "--kv-rotate"
        batch = "--prompt-batch"; window = "--window"; tail_skip = "--tail-skip"
        lookup = "--lookup"; draft_vocab = "--draft-vocab"
        stage_mib = "--stage-mib"; stage_ahead = "--stage-ahead"
        stage_read_mib = "--stage-read-mib"; cpu_share = "--cpu-share"
        temp = "--temperature"; top_k = "--top-k"; top_p = "--top-p"; min_p = "--min-p"
    }
    foreach ($fld in $fieldMap.Keys) {
        if (-not $tf.ContainsKey($fld)) { continue }
        $v = Convert-ArgValue $tf[$fld]
        if ($v -eq "") { continue }
        $val[$fieldMap[$fld]] = $v
    }
    # --phase-swap is two fields in one flag: the free VRAM a prompt read keeps,
    # then an answer's. The preset names them separately, so they are joined here.
    if ($tf.ContainsKey("phase_prefill") -and $tf.ContainsKey("phase_decode")) {
        $ppv = Convert-ArgValue $tf["phase_prefill"]
        $pdv = Convert-ArgValue $tf["phase_decode"]
        if ($ppv -ne "" -and $pdv -ne "") { $val["--phase-swap"] = "$ppv,$pdv" }
    }
    if ($tf.ContainsKey("draft")) {
        $isDraft = $false
        if ($tf["draft"] -is [bool]) { $isDraft = [bool]$tf["draft"] }
        else { $isDraft = ("$($tf["draft"])" -eq "true" -or "$($tf["draft"])" -eq "1" -or "$($tf["draft"])" -eq "on") }
        if ($isDraft) { $val["--no-draft"] = "off" } else { $val["--no-draft"] = "on" }
    }
    # The template's extra text carries any flag the fields do not name, such
    # as Inkling 2's --attn-requant. Only this arch's own rows are accepted.
    $ex = ""
    if ($tf.ContainsKey("extra")) { $ex = "$($tf["extra"])" }
    if ($ex.Trim()) {
        $tk = @($ex.Trim() -split '\s+' | Where-Object { $_ })
        $i = 0
        while ($i -lt $tk.Count) {
            $t = "$($tk[$i])"
            if (-not $t.StartsWith("--")) { $i++; continue }
            $xv = ""
            if (($i + 1) -lt $tk.Count -and -not "$($tk[$i + 1])".StartsWith("--")) { $xv = "$($tk[$i + 1])"; $i++ }
            $row = Get-FlagRowByName $t
            if ($row -and -not ($row.Env -or $row.Test -or $row.Src) -and (Test-FlagArch $row @{ arch = $flagArch })) {
                if ("$($row.Kind)" -eq "switch") { $val[$t] = "on" }
                elseif ($xv -ne "") { $val[$t] = $xv }
            }
            $i++
        }
    }
    $out = [ordered]@{}
    foreach ($r in @(Get-FlagAll)) {
        if ($r.Env -or $r.Test -or $r.Src) { continue }
        if (-not (Test-FlagArch $r @{ arch = $flagArch })) { continue }
        $name = "$($r.Name)"
        $v = ""
        if ($val.ContainsKey($name)) { $v = "$($val[$name])" }
        $out[$name] = $v
    }
    return $out
}


# Copy the legacy model fields into args. Save-Catalog calls this for every row
# so the two shapes never diverge. MTP is made explicit here; the window is left
# alone, because lookup guessing works with the draft block off.
function Sync-ModelFieldsToArgs($m) {
    if (-not $m) { return }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map) {
        $a = "$(Get-RowField $m "arch")"
        if (-not $a) { $a = "$(Get-RowField $m "family")" }
        $map = New-ModelFlags $a
    }
    $pairs = [ordered]@{
        ctx = "--max-context"; kv = "--kv"; threads = "--threads"; batch = "--prompt-batch"
        window = "--window"; tail_skip = "--tail-skip"; swaps = "--expert-swaps"
        ram_experts = "--ram-experts-mib"; vram_reserve = "--vram-reserve-mib"
        temp = "--temperature"; top_k = "--top-k"; top_p = "--top-p"; min_p = "--min-p"
        lookup = "--lookup"; draft_vocab = "--draft-vocab"; draft_model = "--draft-model"
        batch_mtp = "--batch-mtp"; stage_mib = "--stage-mib"; stage_ahead = "--stage-ahead"
        stage_read_mib = "--stage-read-mib"; cpu_share = "--cpu-share"
    }
    foreach ($k in $pairs.Keys) {
        $v = Get-RowField $m $k
        if ($null -eq $v) { continue }
        # Blank means the engine decides: drop a fixed value the map still holds.
        if ("$v" -eq "") { [void]$map.Remove($pairs[$k]); continue }
        $map[$pairs[$k]] = Convert-ArgValue $v
    }
    # --phase-swap takes its two numbers as one argument: the free VRAM a prompt read keeps, then an answer's.
    $pp = Get-RowField $m "phase_prefill"
    $pd = Get-RowField $m "phase_decode"
    if ("$pp" -ne "" -and "$pd" -ne "") { $map["--phase-swap"] = "$pp,$pd" }
    else { [void]$map.Remove("--phase-swap") }
    $draft = Get-RowField $m "draft"
    if ($null -ne $draft) {
        $isDraft = $false
        if ($draft -is [bool]) { $isDraft = [bool]$draft }
        else { $isDraft = ("$draft" -eq "true" -or "$draft" -eq "1" -or "$draft" -eq "on") }
        if ($isDraft) {
            $map["--no-draft"] = "off"
        } else {
            # Draft off does not pull the window: lookup guessing still needs it.
            $map["--no-draft"] = "on"
        }
    }
    $kvWhole = Get-RowField $m "kv_whole"
    if ($null -ne $kvWhole) {
        if (Test-RowOn $kvWhole) { $map["--kv-whole"] = "on" } else { $map["--kv-whole"] = "off" }
    }
    $kvRotate = Get-RowField $m "kv_rotate"
    if ($null -ne $kvRotate) {
        if (Test-RowOn $kvRotate) { $map["--kv-rotate"] = "on" } else { $map["--kv-rotate"] = "off" }
    }
    Set-ModelArgs $m $map
}


# The engine arguments a launcher writes, in registry order. A switch is sent
# only when its value is "on"; a value flag only when its value is not blank.
# Only one of --batch/--slots and one of --tail-skip/--skip-weight is ever sent,
# even if a hand-edited map still holds both.
function Get-ModelEngineArgs($m) {
    if (-not $m) { return @() }
    $m0 = Convert-ArgsToMap $m
    if ($null -eq $m0 -or $m0.Count -eq 0) { [void](Initialize-ModelArgs $m) }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map) { return @() }
    # Work on a copy. Convert-ArgsToMap hands out one cached map per row, so a
    # Remove below would strip the row itself of every blank-valued flag: the
    # first launch succeeded, the map in memory lost --phase-swap and the four
    # staging keys, and the next start said the launcher was incomplete.
    $copy = [ordered]@{}
    foreach ($k in @($map.Keys)) { $copy[$k] = $map[$k] }
    $map = $copy
    # --phase-swap takes its two numbers as one argument: the free VRAM a prompt read keeps, then an answer's.
    $pp = Get-RowField $m "phase_prefill"
    $pd = Get-RowField $m "phase_decode"
    if ("$pp" -ne "" -and "$pd" -ne "") { $map["--phase-swap"] = "$pp,$pd" }
    else { [void]$map.Remove("--phase-swap") }
    # A blank field never sends a fixed value the map still carried from an
    # older preset: the engine's own default decides.
    foreach ($k in $script:ArgFieldPairs.Keys) {
        $f = $script:ArgFieldPairs[$k]
        if ("$(Get-RowField $m $f)" -eq "") { [void]$map.Remove($k) }
    }
    $slotsSet = ($map.Contains("--slots") -and "$($map["--slots"])" -ne "")
    $skipSet = ($map.Contains("--skip-weight") -and "$($map["--skip-weight"])" -ne "")
    $out = @()
    foreach ($r in @(Get-FlagAll)) {
        if ($r.Env -or $r.Test -or $r.Src) { continue }
        $name = "$($r.Name)"
        if (-not $map.Contains($name)) { continue }
        if ($slotsSet -and $name -eq "--batch") { continue }
        if ($skipSet -and $name -eq "--tail-skip") { continue }
        $v = "$($map[$name])"
        if ("$($r.Kind)" -eq "switch") {
            if ($v -eq "on") { $out += $name }
            continue
        }
        if ($v -ne "") { $out += $name; $out += $v }
    }
    return @($out)
}


# The registry rows this launcher still lacks. The lab SelfTest and
# Get-ModelProblem both read this.
function Test-LauncherComplete($m) {
    $miss = @()
    $map = Convert-ArgsToMap $m
    foreach ($r in @(Get-FlagAll)) {
        if ($r.Env -or $r.Test -or $r.Src) { continue }
        if (-not (Test-FlagArch $r $m)) { continue }
        $name = "$($r.Name)"
        $has = $false
        if ($null -ne $map -and $map.Contains($name)) { $has = $true }
        if (-not $has) { $miss += $name }
    }
    return @($miss)
}


# One line when MTP and the rest of the decode block disagree, else "". It reads
# args (the values the engine is sent) and the model file's own nextn block, not
# the family default.
function Test-MtpSetting($m) {
    if (-not $m) { return "" }
    $map = Convert-ArgsToMap $m
    if ($null -eq $map) { return "" }
    $caps = Get-ModelCaps $m
    $noDraft = ""
    if ($map.Contains("--no-draft")) { $noDraft = "$($map["--no-draft"])" }
    $win = ""
    if ($map.Contains("--window")) { $win = "$($map["--window"])" }
    if ($win -ne "") {
        $w = 0
        if (-not [int]::TryParse($win, [ref]$w) -or $w -lt 1) { return "window must be 1 or more (--window)" }
    }
    if ($caps.Known) {
        if (-not $caps.Mtp) {
            if ($noDraft -ne "on") { return ("this file has no MTP block, so MTP must be off (--no-draft on): " + $caps.MtpWhy) }
        } elseif ($noDraft -ne "off") {
            return ("this file carries an MTP block, so MTP stays on (--no-draft off); " + $caps.MtpWhy)
        }
    } else {
        # The file is offline. Keep the family rule, since its header cannot be read.
        $arch = "$(Get-RowField $m "arch")"
        if (-not $arch) { $arch = Get-FlagArch $m }
        $archRow = Get-ArchRow $arch
        if ($archRow -and -not $archRow.Mtp -and $noDraft -ne "on" -and $noDraft -ne "off") {
            return "the launcher must say MTP on or off (--no-draft)"
        }
    }
    $bmtp = ""
    if ($map.Contains("--batch-mtp")) { $bmtp = "$($map["--batch-mtp"])" }
    if ($bmtp -eq "on") {
        $bv = ""
        if ($map.Contains("--batch")) { $bv = "$($map["--batch"])" }
        $b = 0
        if (-not ($bv -and [int]::TryParse($bv, [ref]$b) -and $b -ge 1)) { return "batch-mtp needs --batch of 1 or more (--batch-mtp)" }
        if ($caps.Known -and -not $caps.Mtp) { return "batch-mtp needs an MTP block in the model (--batch-mtp)" }
        if ($noDraft -ne "off") { return "batch-mtp needs a draft block (--batch-mtp)" }
    }
    $dm = ""
    if ($map.Contains("--draft-model")) { $dm = "$($map["--draft-model"])" }
    if ($dm) {
        if (-not $caps.DraftFile) { return ($caps.DraftWhy + " (--draft-model)") }
        $why = Get-DraftProblem "$(Get-RowField $m "gguf")" $dm
        if ($why) { return ("draft file: " + $why + " (--draft-model)") }
    }
    $dv = ""
    if ($map.Contains("--draft-vocab")) { $dv = "$($map["--draft-vocab"])" }
    if ($dv -and $caps.Known -and -not $caps.Mtp -and -not $dm) { return "draft-vocab needs an MTP block or a draft file (--draft-vocab)" }
    if ($dv -and $noDraft -ne "off") { return "draft-vocab needs a draft block (--draft-vocab)" }
    return ""
}


function Copy-LauncherRow($m) {
    if ($m -is [System.Collections.IDictionary]) {
        $r = [ordered]@{}
        foreach ($k in $m.Keys) { $r[$k] = $m[$k] }
    } else {
        $r = $m.PSObject.Copy()
    }
    $map = Convert-ArgsToMap $m
    if ($null -ne $map) {
        $copy = [ordered]@{}
        foreach ($k in $map.Keys) { $copy[$k] = $map[$k] }
        Set-ModelArgs $r $copy
    }
    return $r
}


# One row becomes a text launcher. Pictures are opt in: the paired projector
# stays on the row, but vision starts off, and the editor turns it on.
function New-AutoLaunchers($m, [switch]$All) {
    if (-not $m) { return @() }
    $base = "$(Get-RowField $m "id")"
    if ($base -match '-vision$') { $base = $base.Substring(0, $base.Length - 7) }
    if (-not $base) { return @() }
    $title = "$(Get-RowField $m "title")" -replace ' pictures$', ''
    $name = "$(Get-RowField $m "name")" -replace ' pictures$', ''
    $text = Copy-LauncherRow $m
    Set-RowField $text "id" $base
    Set-RowField $text "variant" "text"
    Set-RowField $text "vision" $false
    # Keep a picture choice the user already made on this launcher.
    $prev = $null
    if ($script:Cat) {
        foreach ($x in @($script:Cat.models)) { if ("$($x.id)" -eq $base) { $prev = $x; break } }
    }
    if ($prev -and (Test-RowOn (Get-RowField $prev "vision"))) {
        Set-RowField $text "vision" $true
        if (-not "$(Get-RowField $text "mmproj")") {
            Set-RowField $text "mmproj" "$(Get-RowField $prev "mmproj")"
        }
    }
    Set-RowField $text "title" $title
    Set-RowField $text "name" $name
    $mt = Convert-ArgsToMap $text
    if ($null -eq $mt -or $mt.Count -eq 0) { [void](Initialize-ModelArgs $text) }
    $why = Get-ModelProblem $text
    if ($why) { return @() }
    $rows = @($text)
    if (-not $script:Cat) { $script:Cat = [ordered]@{ models = @() } }
    foreach ($row in @($rows)) {
        $id = "$(Get-RowField $row "id")"
        $list = @($script:Cat.models)
        $idx = -1
        for ($i = 0; $i -lt $list.Count; $i++) { if ("$($list[$i].id)" -eq $id) { $idx = $i; break } }
        if ($idx -ge 0) { $list[$idx] = $row } else { $list += $row }
        $script:Cat.models = @($list)
    }
    return @($rows)
}


function Get-EngineFlags {
    # The engine's own usage text is the list of flags it takes. Cached by exe
    # mtime, so a launch cannot pass a flag this engine build does not know.
    $key = ""
    try {
        $fi = Get-Item -LiteralPath $script:Engine
        $key = "$($fi.Length)|$($fi.LastWriteTimeUtc.Ticks)"
    } catch { return @{} }
    if ($script:EngineFlagCache -and $script:EngineFlagCache.Key -eq $key) { return $script:EngineFlagCache.Flags }
    $flags = @{}
    try {
        $txt = (& $script:Engine --help 2>&1 | Out-String)
        foreach ($m in [regex]::Matches($txt, '(--[a-z0-9-]+)')) { $flags[$m.Groups[1].Value] = $true }
    } catch { }
    $script:EngineFlagCache = @{ Key = $key; Flags = $flags }
    return $flags
}


function Get-UnknownEngineArgs($list) {
    $known = Get-EngineFlags
    if ($known.Count -eq 0) { return @() }
    return @(@($list) | Where-Object { "$_".StartsWith('--') -and -not $known.ContainsKey("$_") })
}
