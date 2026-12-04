# HyperStrata lab - the model families the engine runs.
#
# One row per family. Every GGUF arch name, preset family name, display name,
# KV format and per-arch policy the lab knows lives here, so a fourth family is
# one row plus its presets. data.ps1, flags.ps1 and the screens read this table.
#
# Fields on a row:
#   Family        the canonical family name the lab stores and shows
#   Archs         GGUF general.architecture strings; the first is the engine's
#   ScanNames     the arch strings a model scan may create
#   Name          the display name
#   PresetFamily  the family name presets.json uses for this row
#   PresetAliases other preset family names that resolve to this row
#   KvFormats     the KV cache formats the engine accepts, q4_0 first
#   CacheBias     the arch takes --cache-bias
#   Mtp           the arch runs a draft model (MTP) by default
#   Batch         the engine takes --batch and --slots for this arch (Inkling 2 does not)
#   Vision        the arch takes a picture projector (mmproj)
#   NoVision      arch strings inside the family that read no pictures
#   GdnMma        the arch sets STRATA_GDN_MMA in the run config
#   RamExperts    default --ram-experts-mib
#   TailSkip      default --tail-skip: an expert outside VRAM that every token ranks at place
#                 TailSkip + 1 or later is left out.  2 is the standard for all three families
#                 (owner order 2026-11-29): the top two are always computed, and the fields 3-8
#                 are dropped only when they would have to come from the CPU.  Measured at a
#                 12k prompt, 128 tokens, same binary: Qwen 46.4 -> 61.9-65.3, Flint 41-46 ->
#                 65-68, Inkling 39.5 -> 44.8 t/s, prefill unchanged.
#   Window        default --window
#   Lookup        default --lookup
#   AttnRequant   default --attn-requant, blank when unused
#   LoopBf16      default --loop-bf16, blank when unused
#   Refused       known arch strings the engine will not load
#   RefusedNote   the reason shown for a refused arch
#   Guess         name patterns -> family for a discovered file
#   Blurbs        family name -> one-line model description
#   MatchWords    name words that score a setup match
#   Flags         flag name -> arch strings that show it
#   LoopFrom      first core layer of a repeated core, 0 when none
#   LoopTo        last core layer, exclusive
#   LoopRuns      times the core is applied

# The KV formats the engine can run. A row may offer a subset, never more.
$script:ArchKvAccepted = @("q4_0", "q8_0", "fp16")

$script:ArchTable = @(
    @{
        Family = "qwen36"
        Archs = @("qwen35moe", "clover_moe")
        ScanNames = @("qwen35moe", "clover_moe")
        Name = "Qwen3.6"
        PresetFamily = "qwen36"
        PresetAliases = @("tiel36")
        KvFormats = @("q4_0", "q8_0", "fp16")
        CacheBias = $true
        Mtp = $true
        Batch = $true
        Draft = @("mtp", "file")
        Vision = $true
        NoVision = @("clover_moe")
        # The Qwen3.6 chat template has a preserve_thinking switch: an earlier
        # turn may keep its thinking in the prompt. No other family's template
        # has it, so the lab draws the launcher field for this row alone.
        PreserveThinking = $true
        GdnMma = $true
        RamExperts = "-1"
        TailSkip = "2"
        Window = "8"
        Lookup = "2"
        AttnRequant = ""
        LoopBf16 = ""
        Refused = @()
        RefusedNote = ""
        Guess = @(
            @{ Pattern = '(?i)tiel'; Preset = "tiel36" },
            @{ Pattern = '(?i)qwen3\.6|qwen36|kat-coder|kat-agent'; Preset = "qwen36" }
        )
        Blurbs = @{
            "qwen36" = ": Qwen 3.6 35B A3B, native MTP draft, vision when an mmproj is paired"
            "tiel36" = ": Cyber-Tiel coder distill of Qwen 3.6, native MTP draft"
        }
        MatchWords = @("qwen", "tiel", "kat")
        Flags = @{
            "--cache-bias" = @("qwen35moe")
            "--layer-split" = @("qwen35moe", "clover_moe")
        }
        LoopFrom = 0
        LoopTo = 0
        LoopRuns = 0
    },
    @{
        Family = "flint"
        Archs = @("flint")
        ScanNames = @("flint")
        Name = "Flint"
        PresetFamily = "flint"
        PresetAliases = @()
        KvFormats = @("q4_0", "q8_0", "fp16")
        CacheBias = $false
        Mtp = $false
        Batch = $true
        Draft = @()
        Vision = $false
        NoVision = @()
        PreserveThinking = $false
        GdnMma = $false
        RamExperts = ""
        TailSkip = "2"
        Window = "1"
        Lookup = "0"
        AttnRequant = ""
        LoopBf16 = ""
        Refused = @()
        RefusedNote = ""
        Guess = @(
            @{ Pattern = '(?i)flint'; Preset = "flint" }
        )
        Blurbs = @{
            "flint" = ": Flint 40B A2.5B MoE, text only, no draft block, temp 0.6"
        }
        MatchWords = @("flint")
        Flags = @{
            "--layer-split" = @("flint")
        }
        LoopFrom = 0
        LoopTo = 0
        LoopRuns = 0
    },
    @{
        Family = "inkling2"
        Archs = @("inkling2")
        ScanNames = @("inkling2")
        Name = "Inkling 2"
        PresetFamily = "inkling2"
        PresetAliases = @()
        KvFormats = @("q4_0", "q8_0", "fp16")
        CacheBias = $false
        Mtp = $false
        Batch = $false
        Draft = @("file")
        Vision = $true
        NoVision = @()
        PreserveThinking = $false
        GdnMma = $false
        RamExperts = ""
        TailSkip = "2"
        Window = "1"
        Lookup = "2"
        AttnRequant = "q5_0"
        LoopBf16 = "on"
        Refused = @("inkling2_loop")
        RefusedNote = "Inkling 2 Mini runs the 48-layer official file; the 24-layer loop file is a different model"
        Guess = @(
            @{ Pattern = '(?i)inkling'; Preset = "inkling2" }
        )
        Blurbs = @{
            "inkling2" = ": Inkling 2 Mini, loop layout, KV q4_0, q8_0 or fp16 (q8_0 and fp16 are opt-in)"
        }
        MatchWords = @("inkling")
        Flags = @{
            "--attn-requant" = @("inkling2")
            "--loop-bf16" = @("inkling2")
        }
        LoopFrom = 6
        LoopTo = 18
        LoopRuns = 3
    },
    @{
        Family = "qwen4"
        Archs = @("qwen4exp")
        ScanNames = @("qwen4exp")
        Name = "Qwen4"
        PresetFamily = "qwen4"
        PresetAliases = @()
        KvFormats = @("q4_0", "q8_0", "fp16")
        CacheBias = $false
        Mtp = $false
        Batch = $true
        Draft = @("mtp")
        Vision = $false
        NoVision = @()
        PreserveThinking = $true
        GdnMma = $true
        RamExperts = "-1"
        TailSkip = "2"
        Window = "8"
        Lookup = "2"
        AttnRequant = ""
        LoopBf16 = ""
        Refused = @()
        RefusedNote = ""
        Guess = @(
            @{ Pattern = '(?i)qwen4'; Preset = "qwen4" }
        )
        Blurbs = @{
            "qwen4" = ": Qwen4 35B A3B, hybrid GDN/attention, MTP drafter pending (phase 8)"
        }
        MatchWords = @("qwen4")
        Flags = @{}
        LoopFrom = 0
        LoopTo = 0
        LoopRuns = 0
    }
)

# The whole table, in order.
function Get-ArchTable {
    return $script:ArchTable
}

# One row for any name: a canonical family, a GGUF arch, a preset family or a
# preset alias. Unknown names return $null.
function Get-ArchRow([string]$key) {
    if (-not $key) { return $null }
    foreach ($r in @($script:ArchTable)) {
        if ("$($r.Family)" -eq $key) { return $r }
        if ("$($r.PresetFamily)" -eq $key) { return $r }
        if (@($r.Archs) -contains $key) { return $r }
        if (@($r.PresetAliases) -contains $key) { return $r }
    }
    return $null
}

# The canonical family for any name, or "" when unknown.
function Get-ArchFamily([string]$key) {
    $r = Get-ArchRow $key
    if ($r) { return "$($r.Family)" }
    return ""
}

# The display name for any family, GGUF arch, preset family or alias, or "".
function Get-ArchDisplay([string]$key) {
    $r = Get-ArchRow $key
    if ($r) { return "$($r.Name)" }
    return ""
}

# True when the string is one of the GGUF arch names the engine runs.
function Test-KnownArch([string]$arch) {
    if (-not $arch) { return $false }
    foreach ($r in @($script:ArchTable)) {
        if (@($r.Archs) -contains $arch) { return $true }
    }
    return $false
}

# The engine arch a flag row is matched against, or "" when unknown.
function Get-ArchFlagName([string]$key) {
    $r = Get-ArchRow $key
    if ($r) { return (@($r.Archs)[0]) }
    return ""
}

# The KV formats the engine accepts at all. A row offers a subset.
function Get-ArchKvAccepted {
    return @($script:ArchKvAccepted)
}

# Every arch string a model scan may create, in table order.
function Get-ArchScanNames {
    $out = @()
    foreach ($r in @($script:ArchTable)) {
        foreach ($a in @($r.ScanNames)) { $out += $a }
    }
    return @($out)
}

# True when a model scan may create a row with this arch.
function Test-ScanArch([string]$arch) {
    if (-not $arch) { return $false }
    return ((Get-ArchScanNames) -contains $arch)
}

# "a, b or c" from a name list.
function Get-ArchListText([string[]]$names) {
    $n = @($names)
    if ($n.Count -eq 0) { return "" }
    if ($n.Count -eq 1) { return "$($n[0])" }
    return ((@($n[0..($n.Count - 2)]) -join ", ") + " or " + "$($n[$n.Count - 1])")
}

# The scan arch names as one sentence fragment.
function Get-ArchScanText {
    return (Get-ArchListText @(Get-ArchScanNames))
}

# Every preset family name and alias, in table order.
function Get-ArchFamilyNames {
    $out = @()
    foreach ($r in @($script:ArchTable)) {
        $out += "$($r.PresetFamily)"
        foreach ($a in @($r.PresetAliases)) { $out += $a }
    }
    return @($out)
}

# The preset family names and aliases as one sentence fragment.
function Get-ArchFamilyText {
    return (Get-ArchListText @(Get-ArchFamilyNames))
}

# True when the arch takes a picture projector.
function Test-ArchVision([string]$arch) {
    $r = Get-ArchRow $arch
    if ($r -and (@($r.NoVision) -contains $arch)) { return $false }
    if ($r) { return [bool]$r.Vision }
    return $false
}

# The draft kinds a family runs: "mtp" for a block inside the model file, "file"
# for a separate drafter, both, or none. Flint has neither, and the picker says
# so instead of showing a dead row.
function Get-ArchDraftKinds([string]$arch) {
    $r = Get-ArchRow $arch
    if ($r -and $null -ne $r.Draft) { return @($r.Draft) }
    return @()
}

function Test-ArchDraftFile([string]$arch) {
    return (@(Get-ArchDraftKinds $arch) -contains "file")
}

function Test-ArchDraftMtp([string]$arch) {
    return (@(Get-ArchDraftKinds $arch) -contains "mtp")
}

# The sentence a family without a draft gets.
function Get-ArchDraftWhy([string]$arch) {
    $r = Get-ArchRow $arch
    if (-not $r) { return "this file's family is unknown, so no drafter is offered" }
    if (@(Get-ArchDraftKinds $arch).Count -eq 0) {
        return ("this family has no draft: " + $r.Name + " has no MTP block and the engine runs no separate drafter for it")
    }
    if (-not (Test-ArchDraftFile $arch)) {
        return ("this family drafts only from its own MTP block; a separate file is not used")
    }
    return ""
}

# True when the engine refuses this known arch.
function Test-ArchRefused([string]$arch) {    if (-not $arch) { return $false }
    foreach ($r in @($script:ArchTable)) {
        if (@($r.Refused) -contains $arch) { return $true }
    }
    return $false
}

# The refusal reason for a refused arch, else "".
function Get-ArchRefusedNote([string]$arch) {
    foreach ($r in @($script:ArchTable)) {
        if (@($r.Refused) -contains $arch) { return "$($r.RefusedNote)" }
    }
    return ""
}

# The family a discovered file's name suggests, else "".
function Get-ArchGuess([string]$name) {
    if (-not $name) { return "" }
    foreach ($r in @($script:ArchTable)) {
        foreach ($g in @($r.Guess)) {
            if ($name -match "$($g.Pattern)") { return "$($g.Preset)" }
        }
    }
    return ""
}

# The arch strings that show one flag, else an empty list.
function Get-ArchFlagArchs([string]$arch, [string]$flag) {
    $r = Get-ArchRow $arch
    if (-not $r -or -not $r.Flags) { return @() }
    if (-not $r.Flags.ContainsKey($flag)) { return @() }
    return @($r.Flags[$flag])
}

# Every setup match word, in table order.
function Get-ArchMatchWords {
    $out = @()
    foreach ($r in @($script:ArchTable)) {
        foreach ($w in @($r.MatchWords)) { $out += $w }
    }
    return @($out)
}
