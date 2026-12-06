# HyperStrata lab - the engine flag registry.
#
# One row per option in `hyper --help`, in the engine's own words, shortened to
# one line. This is the only list of engine flags: the editor's reference pane
# reads it, and the -SelfTest check compares it with the help text of the
# engine on this PC, so a flag the build drops or adds is reported at once.

# Render caches: one value and one availability per flag row per model, cleared
# by every write. The editor asks for a row several times a frame, and each ask
# was a chain of PowerShell calls.
$script:FlagValFor = $null
$script:FlagValNow = @{}
$script:FlagAvFor = $null
$script:FlagAvNow = @{}
#
# Fields on a row:
#   Name    the option as the engine spells it, leading dashes included
#   Kind    switch | number | text | list
#   Group   the section header the pane draws
#   Arches  empty = every family; else the arch names the row is shown for
#   Default the engine's own default, shortened
#   Help    the engine's one-line meaning
#   Field   the model field that stores it, when one already exists
#   Float   a number field that takes a fraction
#   Step    the step -/+ uses
#   Src     "settings" or "run" when the lab, not this pane, owns the value
#   Test    test only: visible, never written to a run config
#   Env     an environment variable, not a flag
#   LabSet  the value the lab puts in a run's environment

$script:FlagRegistry = @(
    @{ Name = "--max-context"; Kind = "number"; Group = "CONTEXT"; Arches = @(); Default = "8192"; Field = "ctx"; Step = 4096;
       Help = "tokens the attention caches hold" },
    @{ Name = "--kv"; Kind = "text"; Group = "CONTEXT"; Arches = @(); Default = "q4_0"; Field = "kv";
       Help = "the K and V cache format: q4_0, q8_0 or fp16" },
    @{ Name = "--kv-whole"; Kind = "switch"; Group = "CONTEXT"; Arches = @(); Default = "off";
       Help = "give the attention caches the whole context at load" },
    @{ Name = "--kv-rotate"; Kind = "switch"; Group = "CONTEXT"; Arches = @(); Default = "off";
       Help = "turn each KV head by an orthonormal Hadamard so q4_0 keeps more of it" },

    @{ Name = "--threads"; Kind = "number"; Group = "CPU"; Arches = @(); Default = "auto"; Field = "threads"; Step = 1;
       Help = "CPU threads for the experts that are not in VRAM" },
    @{ Name = "--cpu-cores"; Kind = "text"; Group = "CPU"; Arches = @(); Default = "off"; Src = "settings"; SrcMode = "cores";
       Help = "keep the process on whole physical cores: 0-7 or 1,3-5" },
    @{ Name = "--cpu-threads"; Kind = "text"; Group = "CPU"; Arches = @(); Default = "off"; Src = "settings"; SrcMode = "threads";
       Help = "keep the process on these logical processors: 0-11" },

    @{ Name = "--expert-swaps"; Kind = "number"; Group = "EXPERTS"; Arches = @(); Default = "64"; Field = "swaps"; Step = 8;
       Help = "experts on their way into VRAM while an answer is written" },
    @{ Name = "--ram-experts-mib"; Kind = "number"; Group = "EXPERTS"; Arches = @(); Default = "auto"; Field = "ram_experts"; Step = 256;
       Help = "RAM held for the experts outside VRAM (auto = the most used)" },
    @{ Name = "--lock-experts"; Kind = "switch"; Group = "EXPERTS"; Arches = @(); Default = "off";
       Help = "lock the experts outside VRAM in RAM so nothing drops them" },
    @{ Name = "--no-gpu-experts"; Kind = "switch"; Group = "EXPERTS"; Arches = @(); Default = "off";
       Help = "keep every routed expert on the CPU" },
    @{ Name = "--expert-profile"; Kind = "text"; Group = "EXPERTS"; Arches = @(); Default = "the pack"; Src = "run";
       Help = "expert use counts: read to choose the cache, written on exit" },
    @{ Name = "--vram-reserve-mib"; Kind = "number"; Group = "EXPERTS"; Arches = @(); Default = "auto"; Field = "vram_reserve"; Step = 64;
       Help = "VRAM left free beside the expert cache; auto follows the card, 128 at least" },
    @{ Name = "--vram-pool"; Kind = "switch"; Group = "EXPERTS"; Arches = @(); Default = "off";
       Help = "claim the card's VRAM once at load and move it between caches" },
    @{ Name = "--layer-split"; Kind = "text"; Group = "EXPERTS"; ArchFlags = $true; Default = "first card";
       Help = "the model's layers across CUDA devices: auto, 20 or 20,30" },
    @{ Name = "--any-node"; Kind = "switch"; Group = "EXPERTS"; Arches = @(); Default = "off";
       Help = "let the CPU threads run on any NUMA node" },

    @{ Name = "--prompt-batch"; Kind = "number"; Group = "PROMPT"; Arches = @(); Default = "1024"; Field = "batch"; Step = 128;
       Help = "prompt tokens read at a time; about 1.4 MiB of VRAM each" },
    @{ Name = "--stage-mib"; Kind = "number"; Group = "PROMPT"; Arches = @(); Default = "128 / 2048"; Step = 128;
       Help = "VRAM the experts outside the cache pass through in a batch" },
    @{ Name = "--stage-ahead"; Kind = "number"; Group = "PROMPT"; Arches = @(); Default = "1024"; Step = 128;
       Help = "from N tokens, a batch copies those experts before it routes" },
    @{ Name = "--stage-read-mib"; Kind = "number"; Group = "PROMPT"; Arches = @(); Default = "2048"; Step = 128;
       Help = "a prompt read of several batches grows the staging buffer to N" },
    @{ Name = "--phase-swap"; Kind = "text"; Group = "PROMPT"; Arches = @(); Default = "off"; Field = "phase_prefill";
       Help = "P,D: free VRAM the expert cache gives up for a prompt read (P) and fills back for the answer (D); the experts leave least used first and come back most used first. Unset, the engine applies its family's own pair (1024,512 for every family today)" },
    @{ Name = "--cpu-share"; Kind = "number"; Group = "PROMPT"; Arches = @(); Default = "auto"; Float = $true; Step = 0.05;
       Help = "share of those experts the CPU computes meanwhile (0 = none)" },

    @{ Name = "--window"; Kind = "number"; Group = "DECODE"; Arches = @(); Default = "8"; Field = "window"; Step = 1;
       Help = "the most tokens that go through the model at once" },
    @{ Name = "--lookup"; Kind = "number"; Group = "DECODE"; Arches = @(); Default = "8"; Step = 1;
       Help = "guess what followed a repeat of the last N or more tokens" },
    @{ Name = "--no-draft"; Kind = "switch"; Group = "DECODE"; Arches = @(); Default = "off";
       Help = "do not run the block that guesses ahead" },
    @{ Name = "--draft-model"; Kind = "text"; Group = "DECODE"; Arches = @(); Default = "in the model";
       Help = "a file of the same model to take that block from" },
    @{ Name = "--draft-vocab"; Kind = "number"; Group = "DECODE"; Arches = @(); Default = "131072"; Step = 4096;
       Help = "the block guesses among the vocabulary's first N (0 = all)" },
    @{ Name = "--no-graphs"; Kind = "switch"; Group = "DECODE"; Arches = @(); Default = "off";
       Help = "launch a token's kernels one by one instead of a CUDA graph" },
    @{ Name = "--batch"; Kind = "number"; Group = "DECODE"; Arches = @(); Default = "0"; Step = 1;
       Help = "N answers written together, each with its own state" },
    @{ Name = "--slots"; Kind = "number"; Group = "DECODE"; Arches = @(); Default = "0"; Step = 1;
       Help = "the same as --batch: N answers written together" },
    @{ Name = "--batch-mtp"; Kind = "switch"; Group = "DECODE"; Arches = @(); Default = "off";
       Help = "with --batch and a draft block: each answer checks its guess" },
    @{ Name = "--eos-ids"; Kind = "list"; Group = "DECODE"; Arches = @(); Default = "the file's";
       Help = "tokens that end a reply" },

    @{ Name = "--prompt-cache"; Kind = "number"; Group = "CACHE"; Arches = @(); Default = "6"; Step = 1;
       Help = "checkpoints kept of a conversation, about 63 MiB each on Qwen3.6" },
    @{ Name = "--prompt-cache-every"; Kind = "number"; Group = "CACHE"; Arches = @(); Default = "2048"; Step = 256;
       Help = "a checkpoint every N prompt tokens (0 = none)" },
    @{ Name = "--conversation-cache-mib"; Kind = "number"; Group = "CACHE"; Arches = @(); Default = "0"; Step = 256;
       Help = "RAM for parked conversations, so several can take turns" },
    @{ Name = "--conversation-cache-slots"; Kind = "number"; Group = "CACHE"; Arches = @(); Default = "4"; Step = 1;
       Help = "parked conversations at most" },
    @{ Name = "--conversation-cache-min-tokens"; Kind = "number"; Group = "CACHE"; Arches = @(); Default = "1024"; Step = 256;
       Help = "a conversation shorter than this is not parked" },
    @{ Name = "--conversation-cache-min-free-mib"; Kind = "number"; Group = "CACHE"; Arches = @(); Default = "2560"; Step = 256;
       Help = "park only while this much physical RAM stays free" },
    @{ Name = "--pinned-session"; Kind = "text"; Group = "CACHE"; Arches = @(); Default = "none";
       Help = "a session file whose conversation stays for the whole run" },

    @{ Name = "--tail-skip"; Kind = "number"; Group = "TUNING"; Arches = @(); Default = "0"; Field = "tail_skip"; Step = 1;
       Help = "leave out experts a window ranks at place N+1 or later" },
    @{ Name = "--skip-weight"; Kind = "number"; Group = "TUNING"; Arches = @(); Default = "0"; Float = $true; Step = 0.05;
       Help = "leave out experts a window weighs under F of their weight" },
    @{ Name = "--cache-bias"; Kind = "number"; Group = "TUNING"; ArchFlags = $true; Default = "0"; Float = $true; Step = 0.05;
       Help = "add F to a router score for each expert that is in VRAM" },

    @{ Name = "--attn-requant"; Kind = "text"; Group = "INKLING"; ArchFlags = $true; Default = "the file's";
       Help = "requantize the attention matrices: q5_0, q4_0 or iq4_nl" },
    @{ Name = "--loop-bf16"; Kind = "switch"; Group = "INKLING"; ArchFlags = $true; Default = "off";
       Help = "the loop controllers' matrices in BF16, not F32" },

    @{ Name = "--temperature"; Kind = "number"; Group = "SAMPLING"; Arches = @(); Default = "greedy"; Field = "temp"; Float = $true; Step = 0.05;
       Help = "sampling temperature for --tokens" },
    @{ Name = "--top-k"; Kind = "number"; Group = "SAMPLING"; Arches = @(); Default = "0"; Field = "top_k"; Step = 1;
       Help = "top-k cut for --tokens" },
    @{ Name = "--top-p"; Kind = "number"; Group = "SAMPLING"; Arches = @(); Default = "1"; Field = "top_p"; Float = $true; Step = 0.05;
       Help = "nucleus cut for --tokens" },
    @{ Name = "--min-p"; Kind = "number"; Group = "SAMPLING"; Arches = @(); Default = "0"; Field = "min_p"; Float = $true; Step = 0.01;
       Help = "minimum probability for --tokens" },

    @{ Name = "--images"; Kind = "text"; Group = "TEST ONLY"; Arches = @(); Default = "none"; Test = $true;
       Help = "with --tokens: the prompt's pictures" },
    @{ Name = "--image-pad"; Kind = "number"; Group = "TEST ONLY"; Arches = @(); Default = "none"; Test = $true; Step = 1;
       Help = "the token whose runs in --tokens are the pictures' places" },
    @{ Name = "--dump-layers"; Kind = "switch"; Group = "TEST ONLY"; Arches = @(); Default = "off"; Test = $true;
       Help = "print a checksum of every layer's stages to stderr" },
    @{ Name = "--top-probs"; Kind = "number"; Group = "TEST ONLY"; Arches = @(); Default = "none"; Test = $true; Step = 1;
       Help = "with --tokens: print the N most likely ids of every step" },
    @{ Name = "--follow"; Kind = "list"; Group = "TEST ONLY"; Arches = @(); Default = "none"; Test = $true;
       Help = "with --tokens: write these tokens in place of the ones picked" },
    @{ Name = "--check-batch"; Kind = "number"; Group = "TEST ONLY"; Arches = @(); Default = "none"; Test = $true; Step = 1;
       Help = "answer K prompts alone and then together, compared" },
    @{ Name = "--seed"; Kind = "number"; Group = "TEST ONLY"; Arches = @(); Default = "greedy"; Test = $true; Step = 1;
       Help = "sampling seed for --tokens" }
)

# Environment variables the engine documents, plus the ones the lab sets for a
# run. They are not flags and never go into `extra`: they belong to the server
# process that the lab starts.
$script:EnvRegistry = @(
    @{ Name = "STRATA_ROUTE_TAIL_SKIP"; Kind = "text"; Group = "ENVIRONMENT"; Arches = @(); Default = "unset"; Env = $true;
       Help = "in place of --tail-skip (0 turns it off)" },
    @{ Name = "STRATA_FREEZE_EXPERTS"; Kind = "switch"; Group = "ENVIRONMENT"; Arches = @(); Default = "unset"; Env = $true;
       Help = "hold the expert split still, so a repeat answer is bit for bit" },
    @{ Name = "STRATA_BATCH_MTP"; Kind = "switch"; Group = "ENVIRONMENT"; Arches = @(); Default = "unset"; Env = $true;
       Help = "the same as --batch-mtp" },
    @{ Name = "STRATA_GDN_MMA"; Kind = "switch"; Group = "ENVIRONMENT"; Arches = @(); Default = "unset"; Env = $true; LabSet = "1";
       Help = "Qwen3.6: prefill through chunked GDN MMA; decode unchanged" },
    @{ Name = "STRATA_REQUEST_LINES"; Kind = "switch"; Group = "ENVIRONMENT"; Arches = @(); Default = "unset"; Env = $true;
       Help = "also print the machine-readable request line a tray or a script parses; the lab reads its own summary without it" },
    @{ Name = "STRATA_HOLD_EXPERTS"; Kind = "text"; Group = "ENVIRONMENT"; Arches = @(); Default = "unset"; Env = $true;
       Help = "0 turns off holding the experts outside VRAM in RAM after the load" },
    @{ Name = "STRATA_WARM"; Kind = "text"; Group = "ENVIRONMENT"; Arches = @(); Default = "unset"; Env = $true;
       Help = "the load's page warm: prefetch or twopass (unset reads and touches each window)" }
)

function Get-FlagRegistry { return @($script:FlagRegistry) }
function Get-EnvRegistry { return @($script:EnvRegistry) }

function Get-FlagRowByName([string]$name) {
    foreach ($r in @(Get-FlagAll)) { if ("$($r.Name)" -eq $name) { return $r } }
    return $null
}

# Every row the pane can draw, flags first, the environment table last.
function Get-FlagAll { return (@($script:FlagRegistry) + @($script:EnvRegistry)) }

# The arch decides which rows are shown. A row with no arch falls back to its
# family, which is what a preset carries before a file is picked.
function Get-FlagArch($m) {
    $arch = ""
    if ($m) { $arch = "$($m.arch)" }
    if ($arch) { return $arch }
    if (-not $m) { return "" }
    # A row with no arch falls back to its family through the arch table.
    return (Get-ArchFlagName "$($m.family)")
}

function Test-FlagArch($row, $m) {
    if (-not $row) { return $false }
    $mine = Get-FlagArch $m
    # An arch-only flag names its arch strings in the arch table.
    if ($row.ArchFlags) {
        return ((@(Get-ArchFlagArchs $mine "$($row.Name)")) -contains $mine)
    }
    $arch = @($row.Arches)
    if ($arch.Count -eq 0) { return $true }
    return ($arch -contains $mine)
}

# The values a row accepts, when the set is closed. kv is the only one, and the
# arch decides it: Inkling 2 has q4_0 alone.
function Get-FlagValues($m, $row) {
    if (-not $row) { return @() }
    if ("$($row.Name)" -eq "--kv") {
        # The arch table owns the list, and the full list is the fallback.
        $r = Get-ArchRow (Get-FlagArch $m)
        if ($r) { return @($r.KvFormats) }
        return @("q4_0", "q8_0", "fp16")
    }
    return @()
}

# A flag that has no model field lives in the model's free-text `extra`, one
# canonical `--name value` per row. Read it without touching storage.
function Get-ExtraFlag($m, [string]$name, [string]$kind) {
    $out = @{ Present = $false; Value = "" }
    if (-not $m -or [string]::IsNullOrWhiteSpace("$($m.extra)")) { return $out }
    $tokens = @("$($m.extra)".Trim() -split '\s+' | Where-Object { $_ })
    for ($i = 0; $i -lt $tokens.Count; $i++) {
        $t = "$($tokens[$i])"
        if ($t -eq $name) {
            $out.Present = $true
            if ($kind -ne "switch" -and ($i + 1) -lt $tokens.Count) {
                $n = "$($tokens[$i + 1])"
                if (-not $n.StartsWith("--")) { $out.Value = $n; return $out }
            }
            return $out
        }
        if ($t.StartsWith("$name=")) {
            $out.Present = $true
            $out.Value = $t.Substring($name.Length + 1)
            return $out
        }
    }
    return $out
}

# Add, change or remove one flag in `extra` in place. A flag appears once: every
# earlier copy and its value are dropped, then the canonical pair goes last.
function Set-ExtraFlag($m, [string]$name, [string]$value, [bool]$remove) {
    if (-not $m) { return }
    $tokens = @()
    if (-not [string]::IsNullOrWhiteSpace("$($m.extra)")) {
        $tokens = @("$($m.extra)".Trim() -split '\s+' | Where-Object { $_ })
    }
    $out = New-Object System.Collections.ArrayList
    $i = 0
    while ($i -lt $tokens.Count) {
        $t = "$($tokens[$i])"
        if ($t -eq $name) {
            $i++
            if ($i -lt $tokens.Count -and -not "$($tokens[$i])".StartsWith("--")) { $i++ }
            continue
        }
        if ($t.StartsWith("$name=")) { $i++; continue }
        [void]$out.Add($t)
        $i++
    }
    if (-not $remove) {
        [void]$out.Add($name)
        if (-not [string]::IsNullOrWhiteSpace($value)) { [void]$out.Add($value) }
    }
    $m.extra = ($out -join " ")
}

# The per-model `args` map is the authoritative value store: flag name to a
# string, "on"/"off" for a switch, "" for the engine default (never emitted).
# The three helpers below read and write it without caring whether it is a JSON
# object or an ordered dictionary, and keep its key order.
function Test-ModelArgs($m) {
    if (-not $m) { return $false }
    return ($null -ne $m.PSObject.Properties["args"] -and $null -ne $m.args)
}

function Test-ModelArg($m, [string]$name) {
    if (-not $name -or -not (Test-ModelArgs $m)) { return $false }
    $a = $m.args
    if ($a -is [System.Collections.IDictionary]) { return $a.Contains($name) }
    return ($null -ne $a.PSObject.Properties[$name])
}

function Get-ModelArg($m, [string]$name) {
    if (-not $name -or -not (Test-ModelArg $m $name)) { return "" }
    $a = $m.args
    if ($a -is [System.Collections.IDictionary]) { return "$($a[$name])" }
    return "$($a.$name)"
}

function Set-ModelArg($m, [string]$name, [string]$value) {
    if (-not $name -or -not (Test-ModelArgs $m)) { return }
    $a = $m.args
    if ($a -is [System.Collections.IDictionary]) { $a[$name] = "$value"; return }
    $a | Add-Member -NotePropertyName $name -NotePropertyValue "$value" -Force
}

# The field name each editable flag stores in the legacy row, for the editor's
# stepper: an edit to the flag updates the twin field, so the two never drift.
$script:FieldFlagMap = @{
    ctx = "--max-context"; threads = "--threads"; batch = "--prompt-batch"
    window = "--window"; tail_skip = "--tail-skip"; swaps = "--expert-swaps"
    kv = "--kv"; temp = "--temperature"; top_k = "--top-k"; top_p = "--top-p"
    min_p = "--min-p"; lookup = "--lookup"; draft_vocab = "--draft-vocab"
    draft_model = "--draft-model"; batch_mtp = "--batch-mtp"; draft = "--no-draft"
    ram_experts = "--ram-experts-mib"; vram_reserve = "--vram-reserve-mib"
    stage_read_mib = "--stage-read-mib"; stage_mib = "--stage-mib"
    phase_prefill = "--phase-swap"; phase_decode = "--phase-swap"
}

function Get-FlagRowForField([string]$key) {
    if (-not $key -or -not $script:FieldFlagMap.ContainsKey($key)) { return $null }
    return (Get-FlagRowByName $script:FieldFlagMap[$key])
}

# Initialize-ModelArgs lives in data.ps1, which loads after this file and owns
# the args map. A second copy here was dead and is gone.

# A frame asks for the same row several times (pane, hint, header). One value
# per row per model is enough; every write path clears this cache.
function Get-FlagValue($m, $row) {
    $k = ""
    if ($null -ne $m -and $null -ne $row) {
        if (-not [object]::ReferenceEquals($script:FlagValFor, $m)) {
            $script:FlagValFor = $m
            $script:FlagValNow = @{}
        }
        $k = "$($row.Name)"
        if ($script:FlagValNow.ContainsKey($k)) { return $script:FlagValNow[$k] }
    }
    $v = Get-FlagValueCore $m $row
    if ($k) { $script:FlagValNow[$k] = $v }
    return $v
}

function Get-FlagValueCore($m, $row) {
    if (-not $row) { return "-" }
    if ($row.Env) {
        $v = [Environment]::GetEnvironmentVariable("$($row.Name)")
        if (-not [string]::IsNullOrWhiteSpace($v)) { return "$v" }
        if ($row.LabSet) { return ("$($row.LabSet)" + " (lab)") }
        return "-"
    }
    if ($row.Test) { return "-" }
    if ($row.Src -eq "settings") {
        try {
            $s = Get-LabSettings
            if ("$($s.Mode)" -ne "$($row.SrcMode)") { return "-" }
            if ("$($row.SrcMode)" -eq "threads") { $l = @($s.Threads) } else { $l = @($s.Cores) }
            $v = (@($l | Sort-Object) -join ",")
            if ([string]::IsNullOrWhiteSpace($v)) { return "-" }
            return $v
        } catch { return "-" }
    }
    if ($row.Src -eq "run") { return (Join-Path (Join-Path "packs" (Get-PackKey $m)) "expert-profile.txt") }
    if (Test-ModelArg $m "$($row.Name)") {
        $av = Get-ModelArgValue $m "$($row.Name)"
        if ("$($row.Name)" -eq "--kv" -and [string]::IsNullOrWhiteSpace($av)) { return "q4_0" }
        if ("$($row.Kind)" -eq "switch") {
            if ($av -eq "off") { return "off" }
            if ($av -eq "on") { return "on" }
            if ([string]::IsNullOrWhiteSpace($av)) { return "-" }
            return "on"
        }
        if ([string]::IsNullOrWhiteSpace($av)) { return "-" }
        return $av
    }
    if ($row.Field) {
        if ("$($row.Field)" -eq "kv") {
            $v = "$($m.kv)"
            if (-not $v) { $v = "q4_0" }
            return $v
        }
        $v = "$($m.($row.Field))"
        if ([string]::IsNullOrWhiteSpace($v)) { return "-" }
        return $v
    }
    $x = Get-ExtraFlag $m "$($row.Name)" "$($row.Kind)"
    if (-not $x.Present) { return "-" }
    if ("$($row.Kind)" -eq "switch") { return "on" }
    if ([string]::IsNullOrWhiteSpace($x.Value)) { return "-" }
    return "$($x.Value)"
}

function Set-FlagRowValue($m, $row, [string]$value) {
    if (-not $m -or -not $row) { return }
    if ($row.Test -or $row.Env -or $row.Src) { return }
    $av = Get-FlagAvailability $m $row
    if (-not $av.Ok) { Toast $av.Why; return }
    Initialize-ModelArgs $m
    # A switch is only ever on or off; anything else is read as on.
    if ("$($row.Kind)" -eq "switch" -and $value -ne "on" -and $value -ne "off") { $value = "on" }
    # A blank value is the engine default, not a parse error.
    if ([string]::IsNullOrWhiteSpace($value) -and "$($row.Kind)" -ne "switch") {
        Set-ModelArgValue $m "$($row.Name)" ""
        return
    }
    if ($row.Field -eq "kv") {
        $list = @(Get-FlagValues $m $row)
        $pick = "$value".ToLowerInvariant()
        if ($list -notcontains $pick) { Toast ("KV must be one of: " + ($list -join ", ")); return }
        Set-ModelArgValue $m "$($row.Name)" $pick
        return
    }
    if ("$($row.Kind)" -eq "number") {
        if ($row.Float) {
            $f = ConvertTo-LabDouble "$value"
            if ($null -eq $f) { Toast "enter a number"; return }
            Set-ModelArgValue $m "$($row.Name)" (Format-LabDouble $f)
        } else {
            $n = 0
            if (-not [int]::TryParse("$value", [ref]$n)) { Toast "enter a whole number"; return }
            Set-ModelArgValue $m "$($row.Name)" "$n"
        }
        return
    }
    # Turning the draft block off pulls the window to 1 in the same write, or
    # the MTP check blocks the run.
    if ("$($row.Name)" -eq "--no-draft" -and $value -eq "on") {
        Set-ModelArgValue $m "--window" "1"
    }
    Set-ModelArgValue $m "$($row.Name)" "$value"
}

# -/+ on the reference pane. A closed set steps to the next value; a number
# moves by its own step; anything else has no step.
function Step-FlagRow($m, $row, [int]$d) {
    if (-not $m -or -not $row) { return $false }
    if ($row.Env -or $row.Test -or $row.Src) { return $false }
    $av = Get-FlagAvailability $m $row
    if (-not $av.Ok) { Toast $av.Why; return $false }
    $list = @(Get-FlagValues $m $row)
    if ($list.Count -gt 0) {
        $cur = Get-FlagValue $m $row
        $at = [Array]::IndexOf($list, $cur)
        if ($at -lt 0) { $at = 0 }
        $next = $list[($at + $d + $list.Count) % $list.Count]
        Set-FlagRowValue $m $row $next
        return $true
    }
    if ("$($row.Kind)" -eq "switch") {
        $cur = Get-FlagValue $m $row
        $next = "on"
        if ($cur -eq "on") { $next = "off" }
        Set-FlagRowValue $m $row $next
        return $true
    }
    if ("$($row.Kind)" -ne "number") { return $false }
    $step = 1
    if ($row.Step) { $step = $row.Step }
    $cur = Get-FlagValue $m $row
    if ($cur -eq "-") { $cur = "0" }
    if ($row.Float) {
        $v = 0.0
        [void][double]::TryParse($cur, [ref]$v)
        $v = [Math]::Round($v + ($step * $d), 2)
        if ($v -lt 0) { $v = 0 }
        Set-FlagRowValue $m $row "$v"
    } else {
        $v = 0
        [void][int]::TryParse($cur, [ref]$v)
        $v = $v + ([int]$step * $d)
        if ($v -lt 0) { $v = 0 }
        Set-FlagRowValue $m $row "$v"
    }
    return $true
}

# One short line about the draft block for the editor. It reads the model file's
# own nextn block first, then the engine args that tune it.
function Get-MtpSummary($m) {
    if (-not $m) { return "" }
    $caps = Get-ModelCaps $m
    if (-not $caps.Known) { return "MTP: the model file is offline, so nothing is changed" }
    if (-not $caps.Mtp) { return "no MTP block in this file; window 1, no draft" }
    $win = "-"
    $winRow = Get-FlagRowByName "--window"
    if ($winRow) {
        $win = Get-FlagValue $m $winRow
        if ([string]::IsNullOrWhiteSpace($win) -or $win -eq "-") { $win = "$($winRow.Default)" }
    }
    $lk = ""
    $lkRow = Get-FlagRowByName "--lookup"
    if ($lkRow) {
        $lk = Get-FlagValue $m $lkRow
        if ([string]::IsNullOrWhiteSpace($lk) -or $lk -eq "-") { $lk = "$($lkRow.Default)" }
    }
    $vocab = ""
    $vRow = Get-FlagRowByName "--draft-vocab"
    if ($vRow) {
        $vocab = Get-FlagValue $m $vRow
        if ([string]::IsNullOrWhiteSpace($vocab) -or $vocab -eq "-") { $vocab = "$($vRow.Default)" }
    }
    $ids = "any id"
    if ($vocab -match '^\d+$' -and [long]$vocab -gt 0) { $ids = ("the first " + $vocab + " ids") }
    $lead = "MTP block (" + $caps.Nextn + " nextn):"
    return ($lead + " window " + $win + ", lookup " + $lk + ", guesses " + $ids)
}


# Whether a flag can change for this model. The file decides MTP; the family
# decides pictures. A flag that cannot change is drawn grey and never sent.
function Get-FlagAvailability($m, $row) {
    $k = ""
    if ($null -ne $m -and $null -ne $row) {
        if (-not [object]::ReferenceEquals($script:FlagAvFor, $m)) {
            $script:FlagAvFor = $m
            $script:FlagAvNow = @{}
        }
        $k = "$($row.Name)"
        if ($script:FlagAvNow.ContainsKey($k)) { return $script:FlagAvNow[$k] }
    }
    $a = Get-FlagAvailabilityCore $m $row
    if ($k) { $script:FlagAvNow[$k] = $a }
    return $a
}

function Get-FlagAvailabilityCore($m, $row) {
    if (-not $row) { return @{ Ok = $true; Why = "" } }
    $caps = Get-ModelCaps $m
    switch ("$($row.Name)") {
        "--no-draft" {
            if ($caps.Known) {
                $state = "off"
                if ($caps.Mtp) { $state = "on" }
                return @{ Ok = $false; Why = ("set from the model file: MTP is " + $state + " (" + $caps.MtpWhy + ")") }
            }
        }
        "--draft-vocab" {
            if ($caps.Known -and -not $caps.Mtp) {
                return @{ Ok = $false; Why = ($caps.MtpWhy + "; there is no draft vocabulary to set") }
            }
        }
        "--batch-mtp" {
            if ($caps.Known -and -not $caps.Mtp) {
                return @{ Ok = $false; Why = ($caps.MtpWhy + "; batch MTP needs the block") }
            }
        }
        "--draft-model" {
            if (-not $caps.DraftFile) { return @{ Ok = $false; Why = $caps.DraftWhy } }
            if (-not "$(Get-RowField $m "draft_model")") { return @{ Ok = $false; Why = "no draft file is set; pick one in the editor's draft file row" } }
        }
        "--batch" {
            $ar = $null
            if ("$($caps.Arch)") { $ar = Get-ArchRow "$($caps.Arch)" }
            if ($ar -and -not (Get-RowField $ar "Batch")) {
                return @{ Ok = $false; Why = ("the " + "$($ar.Name)" + " engine refuses --batch and --slots: it writes one answer at a time") }
            }
        }
        "--slots" {
            $ar = $null
            if ("$($caps.Arch)") { $ar = Get-ArchRow "$($caps.Arch)" }
            if ($ar -and -not (Get-RowField $ar "Batch")) {
                return @{ Ok = $false; Why = ("the " + "$($ar.Name)" + " engine refuses --batch and --slots: it writes one answer at a time") }
            }
        }
    }
    return @{ Ok = $true; Why = "" }
}


# The same rule for the editor's own fields, which are not engine flags.
function Get-FieldAvailability($m, [string]$key) {
    $caps = Get-ModelCaps $m
    if ($key -eq "vision") {
        if (-not $caps.VisionArch) { return @{ Ok = $false; Why = $caps.VisionWhy } }
        if (-not $caps.Mmproj) { return @{ Ok = $false; Why = $caps.VisionWhy } }
        return @{ Ok = $true; Why = "" }
    }
    if ($key -eq "mmproj") {
        if (-not $caps.VisionArch) { return @{ Ok = $false; Why = $caps.VisionWhy } }
        return @{ Ok = $true; Why = "" }
    }
    if ($key -eq "draft") {
        if ($caps.Mtp -or $caps.DraftFile) {
            return @{ Ok = $true; Why = "" }
        }
        return @{ Ok = $false; Why = $caps.DraftWhy }
    }
    if ($key -eq "draft_model") {
        if (-not $caps.DraftFile) { return @{ Ok = $false; Why = $caps.DraftWhy } }
        if ($caps.Mtp) {
            return @{ Ok = $false; Why = "this model has its own MTP block. The engine uses a separate draft head only when the model has none, so this row is off here." }
        }
        return @{ Ok = $true; Why = "" }
    }
    if ($key -eq "draft_vocab" -or $key -eq "batch_mtp") {
        if ($caps.Known -and -not $caps.Mtp -and -not "$(Get-RowField $m "draft_model")") { return @{ Ok = $false; Why = $caps.MtpWhy } }
    }
    return @{ Ok = $true; Why = "" }
}

# The rows the reference pane draws: a group header, then one row per flag. A
# row for another arch is not in the list, so it is never drawn at all, and an
# MTP-only row is not drawn for a file with no MTP block.
function Get-FlagRows($m) {
    $rows = @()
    $group = ""
    $pick = 0
    $mtpOnly = @("--no-draft", "--draft-vocab", "--draft-model", "--batch-mtp")
    foreach ($r in @(Get-FlagAll)) {
        if (-not (Test-FlagArch $r $m)) { continue }
        # The CPU pin and the lab-owned paths are Settings, never launcher rows.
        if ($r.Src) { continue }
        if ($mtpOnly -contains "$($r.Name)") {
            $av = Get-FlagAvailability $m $r
            if (-not $av.Ok) { continue }
        }
        if ("$($r.Group)" -ne $group) {
            $group = "$($r.Group)"
            $rows += @{ T = "g"; Text = $group }
        }
        $rows += @{ T = "r"; Row = $r; P = $pick }
        $pick++
    }
    return @($rows)
}

# The selectable rows alone, so a selection index never lands on a header.
function Get-FlagPickRows($m) {
    $out = @()
    foreach ($r in @(Get-FlagRows $m)) { if ($r.T -eq "r") { $out += $r.Row } }
    return @($out)
}

function Get-FlagHelpLine($row) {
    if (-not $row) { return "" }
    $bits = @()
    if ($row.Env) {
        $bits += "env, not a flag"
        $map = "the environment"
    } else {
        $bits += "$($row.Kind)"
        if ($row.Field) { $map = "field " + "$($row.Field)" }
        elseif ($row.Src -eq "settings") { $map = "Settings" }
        elseif ($row.Src -eq "run") { $map = "the run config" }
        elseif ($row.Test) { $map = "test only, not written" }
        else { $map = "the launcher's flags" }
    }
    $d = "$($row.Default)"
    if (-not $d) { $d = "-" }
    $bits += ("default " + $d)
    $bits += $map
    return (($bits -join ", ") + ": " + "$($row.Help)")
}

# The option names the engine on this PC prints, one per help row. Only a line
# that starts with an option is read, and every option on that line with it, so
# a name quoted inside another option's prose is not counted.
function Get-EngineOptionNames {
    $names = @()
    # This script runs with ErrorActionPreference Stop, and the engine writes its
    # usage to stderr: read it with that preference relaxed, then put it back.
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { $txt = (& $script:Engine --help 2>&1 | Out-String) } catch { $txt = "" }
    $ErrorActionPreference = $old
    if (-not $txt) { return @() }
    foreach ($line in ($txt -split "`n")) {
        $t = $line.TrimStart()
        if (-not $t.StartsWith("--")) { continue }
        $head = ($t -split '\s{2,}')[0]
        foreach ($mt in [regex]::Matches($head, '--([a-z0-9-]+)')) { $names += ("--" + $mt.Groups[1].Value) }
    }
    return @($names | Sort-Object -Unique)
}

# The registry check: every option in the engine help has a row, and every row
# names an option the engine takes. Returns true when the two lists agree.
function Show-FlagRegistryCheck {
    # The registry lists the options a run config can carry. Two options exist
    # only to print something and exit, so they are never in a run: --help and
    # --version. They stay out of the registry and out of this comparison.
    $infoOnly = @("--help", "--version", "-h", "-V")
    $help = @(Get-EngineOptionNames | Where-Object { $infoOnly -notcontains $_ })
    if ($help.Count -eq 0) {
        Write-Host "flags: no engine help to read, check skipped"
        return $true
    }
    $reg = @()
    foreach ($r in @(Get-FlagRegistry)) { $reg += "$($r.Name)" }
    $missing = @($help | Where-Object { $reg -notcontains $_ })
    $extra = @($reg | Where-Object { $help -notcontains $_ })
    $groups = @{}
    foreach ($r in @(Get-FlagRegistry)) {
        $g = "$($r.Group)"
        if (-not $groups.ContainsKey($g)) { $groups[$g] = 0 }
        $groups[$g]++
    }
    $order = @()
    foreach ($r in @(Get-FlagRegistry)) { if ($order -notcontains "$($r.Group)") { $order += "$($r.Group)" } }
    $parts = @()
    foreach ($g in $order) { $parts += ($g + " " + $groups[$g]) }
    Write-Host ("flags: " + $reg.Count + " in the registry (" + ($parts -join ", ") + ")")
    Write-Host ("flags: " + $help.Count + " in hyper --help, " + $missing.Count + " missing, " + $extra.Count + " extra")
    Write-Host ("env:   " + (@(Get-EnvRegistry)).Count + " documented variables")
    foreach ($x in $missing) { Write-Host ("  in help, not in the registry: " + $x) }
    foreach ($x in $extra) { Write-Host ("  in the registry, not in help: " + $x) }
    return (($missing.Count + $extra.Count) -eq 0)
}
