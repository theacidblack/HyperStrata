# HyperStrata lab - Build page: the engine for this PC.

function Add-BuildCmd($body, [string]$label, [string]$text, [int]$width) {
    # One cmake command is longer than the frame. Wrap it at spaces under the
    # label column so no line runs past the edge. The label column is the same
    # 12 cells and two spaces that Field uses, so a command starts in the value
    # column.
    $gut = " " * $script:Gutter
    $lab = $script:LabelW + 2
    $pad = " " * $lab
    $avail = [Math]::Max(24, $width - $script:Gutter - $lab)
    $rest = "$text"
    $first = $true
    while ($rest.Length -gt $avail) {
        $cut = $rest.LastIndexOf(' ', [Math]::Min($avail, $rest.Length - 1))
        if ($cut -lt [int]($avail / 2)) { $cut = $avail }
        $piece = $rest.Substring(0, $cut).TrimEnd()
        $rest = $rest.Substring($cut).TrimStart()
        if ($first) { [void]$body.Add($gut + (Mute (PadT $label $lab)) + (C $script:Log $piece)); $first = $false }
        else { [void]$body.Add($gut + $pad + (C $script:Log $piece)) }
    }
    if ($first) { [void]$body.Add($gut + (Mute (PadT $label $lab)) + (C $script:Log $rest)) }
    else { [void]$body.Add($gut + $pad + (C $script:Log $rest)) }
}

# Every lane the engine builds for, in one list. The first entry is this card and
# resolves its own arch. No digit keys: the list is walked and ticked.
function Get-ArchChoices($specs) {
    $card = "$($specs.ArchReal)"
    if (-not $card) { $card = "$($specs.Arch)" }
    $me = "Current GPU (auto)"
    $meNote = "this card"
    if ($card) { $meNote = "this card, arch $card" }
    return @(
        @($me, $card, $meNote, $true),
        @("Pascal P100", "60-real", "CUDA 12.x only", $false),
        @("Pascal GTX 10", "61-real", "CUDA 12.x only", $false),
        @("Volta V100", "70-real", "CUDA 12.x only", $false),
        @("Turing GTX 16 / RTX 20", "75-real", "CUDA 12 or 13", $false),
        @("Ampere A100 / A30", "80-real", "CUDA 12 or 13", $false),
        @("Ampere RTX 30 / A10 / A40", "86-real", "CUDA 12 or 13", $false),
        @("Ada RTX 40 / L4 / L40", "89-real", "CUDA 12 or 13", $false),
        @("Hopper H100 / H200", "90-real", "CUDA 12 or 13", $false),
        @("Blackwell B100 / B200", "100-real", "CUDA 13 only", $false),
        @("Blackwell B300 / GB300", "103-real", "CUDA 13 only", $false),
        @("Blackwell RTX 50", "120-real", "CUDA 13.0+", $false),
        @("GB10 / DGX Spark", "121-real", "CUDA 13, aarch64, build on the device", $false)
    )
}

# The CPU floors the engine can build for. Not every x86 extension has a floor:
# these are the four the compiler and ggml can target, and the extra AVX-512
# VNNI/VBMI/BF16 and AMX subsets are only used at run time inside our own
# kernels, never as a build floor. Auto is the first entry and never mixes.
function Get-IsaChoices($plan) {
    # A CPU floor is an x86 setting. On an ARM host there is no choice to offer.
    if (-not (Test-LabX86Host)) { return @() }
    # The auto row says what auto does on this machine, not what the ticks resolved
    # to: a ticked list must not make the auto row read "auto (SSE4.2)".
    $hostIsa = Get-LabCpuIsa
    $autoNote = "native on this CPU (" + (Get-IsaFloorLabel $hostIsa) + ")"
    return @(
        @("This CPU (auto)", "auto", $autoNote, $true),
        @("AVX-512", "avx512", "x86-64-v4: Intel Xeon Skylake-X 2017+ / AMD Zen 4 2022+", $false),
        @("AVX2", "avx2", "x86-64-v3: Intel Haswell 2013+ / AMD Zen 2017+", $false),
        @("AVX", "avx", "Intel Sandy Bridge 2011 / AMD Bulldozer 2011, no AVX2", $false),
        @("SSE4.2", "none", "x86-64-v2: Intel Nehalem 2008+ / AMD Bulldozer 2011+", $false)
    )
}

# Two columns when the window is 80 cells or wider, one below. Marks are plain
# so the width is exact; the page already says which key opens the picker.
function Add-ChoiceGrid($body, $lay, $texts, $marks) {
    $n = $texts.Count
    $avail = [Math]::Max(20, $lay.Inner - $script:Gutter)
    if (-not $lay.Medium) {
        for ($i = 0; $i -lt $n; $i++) {
            $m = "  "
            if ($marks[$i]) { $m = "* " }
            [void]$body.Add((Pad (Trunc-End ($m + "$($texts[$i])") $avail)))
        }
        return
    }
    $colW = [int][Math]::Floor($avail / 2)
    $rows = [int][Math]::Ceiling($n / 2)
    for ($r = 0; $r -lt $rows; $r++) {
        $line = ""
        for ($c = 0; $c -lt 2; $c++) {
            $i = 2 * $r + $c
            if ($i -ge $n) { continue }
            $m = "  "
            if ($marks[$i]) { $m = "* " }
            $line += (PadT (Trunc-End ($m + "$($texts[$i])") $colW) $colW)
        }
        [void]$body.Add((Pad $line.TrimEnd()))
    }
}

# A build carries one CUDA toolkit. CUDA 13 dropped sm_60, sm_61 and sm_70;
# sm_100 and newer exist only in CUDA 13. The lanes in between (75, 80, 86,
# 89, 90) build on either. A set mixing the two ends can never configure, so
# the picker refuses the second group at tick time.
function Get-ArchCudaGroup([string]$arch) {
    $digits = "$arch" -replace '[^0-9]', ''
    $n = 0
    if (-not [int]::TryParse($digits, [ref]$n)) { return "any" }
    if ($n -ge 60 -and $n -lt 75) { return "12" }
    if ($n -ge 100) { return "13" }
    return "any"
}

function Get-ArchPickConflict([string]$arch, $picked) {
    $a = "$arch" -replace '[^0-9]', ''
    if ($a -eq "121" -and @($picked).Count -gt 0) {
        return "GB10 (sm_121) is aarch64 and Linux only: tick it alone, in a build made on that machine."
    }
    $ga = Get-ArchCudaGroup $arch
    foreach ($p in @($picked)) {
        $b = "$p" -replace '[^0-9]', ''
        if ($b -eq "121") { return "GB10 (sm_121) is aarch64 and Linux only: it cannot share a build with an x86 lane." }
        $gb = Get-ArchCudaGroup $p
        if (($ga -eq "12" -and $gb -eq "13") -or ($ga -eq "13" -and $gb -eq "12")) {
            return "Pascal and Volta (sm_60, 61, 70) need CUDA 12.x; Blackwell and RTX 50 (sm_100+) need CUDA 13. One build has one toolkit: tick one group or the other."
        }
    }
    return ""
}

function Get-ArchSetConflict($list) {
    $seen = @()
    foreach ($p in @($list)) {
        $c = Get-ArchPickConflict $p $seen
        if ("$c") { return "$c" }
        $seen += $p
    }
    return ""
}

# The CUDA toolkit this build will use. "auto" resolves later from the card;
# a version, a major version or a path pins one of the installed toolkits.
function Get-BuildToolkitChoice($b) {
    if (-not $b) { $b = Get-BuildCached }
    $want = "$($b.Cuda)"
    if (-not $want -or $want -eq "auto") { return $null }
    foreach ($tk in @(Get-CudaToolkits)) {
        if ("$($tk.Path)".ToLowerInvariant() -eq $want.ToLowerInvariant()) { return $tk }
        $v = "$($tk.Version)"
        if ($v -and ($want -eq $v -or $want -eq ($v -split '\.')[0])) { return $tk }
    }
    return $null
}

# The newest installed toolkit that lists every arch and passes the support
# rule. The picker's auto line and the plan's auto choice use the same rule.
function Find-AutoBuildToolkit([string]$archText) {
    $bases = @(Get-ArchBases $archText)
    if ($bases.Count -eq 0) { return $null }
    foreach ($tk in @(Get-CudaToolkits)) {
        if (-not (Test-CudaToolkit $tk $bases).Ok) { continue }
        if (Get-ArchToolkitRule $tk.Version $bases) { continue }
        return $tk
    }
    return $null
}

# Why this toolkit cannot build one lane, or "" when it can. "CUDA 13.3 has no
# sm_60" is the exact sentence the picker shows on a grey row.
function Get-LaneToolkitProblem($tk, [string]$arch) {
    if (-not $tk) { return "" }
    $bases = @(Get-ArchBases $arch)
    if ($bases.Count -eq 0) { return "" }
    $t = Test-CudaToolkit $tk $bases
    if (-not $t.Ok) {
        $r = "$($t.Reason)"
        if ($r -like "its nvcc has no sm_*") { $r = "has no " + $r.Substring(16) }
        return ("CUDA " + $tk.Version + " " + $r)
    }
    return (Get-ArchToolkitRule $tk.Version $bases)
}

function Test-LaneForToolkit($tk, [string]$arch) {
    if (-not $tk) { return $true }
    return ("$(Get-LaneToolkitProblem $tk $arch)" -eq "")
}

# Drop ticks the chosen toolkit cannot build, and drop "current card" when the
# card itself is outside the toolkit. Called when K changes the toolkit and
# when the picker opens. Returns the sentence to show, or "".
function Update-ArchPicksForToolkit {
    $b = Get-BuildCached
    $tk = Get-BuildToolkitChoice $b
    if (-not $tk) { return "" }
    $msg = ""
    $kept = @()
    $dropped = @()
    foreach ($p in @($script:ArchPicked)) {
        if (Test-LaneForToolkit $tk $p) { $kept += $p } else { $dropped += $p }
    }
    if ($dropped.Count -gt 0) {
        $script:ArchPicked = @($kept)
        $msg = ("CUDA " + $tk.Version + " cannot build " + ($dropped -join ";") + "; removed it")
    }
    if ($script:ArchAuto) {
        $specs = Get-SpecsCached
        $card = "$($specs.ArchReal)"
        if (-not $card) { $card = "$($specs.Arch)" }
        if ($card -and -not (Test-LaneForToolkit $tk $card)) {
            $script:ArchAuto = $false
            if (-not $msg) { $msg = ("CUDA " + $tk.Version + " cannot build this card (" + $card + "); tick lanes from the other group") }
        }
    }
    return $msg
}

# K in the GPU picker: auto, then every installed toolkit, newest first.
function Step-ArchToolkit {
    $b = Get-BuildCached
    $opts = @("auto")
    $seen = @{}
    foreach ($tk in @(Get-CudaToolkits)) {
        $v = "$($tk.Version)"
        if (-not $v -or $seen.ContainsKey($v)) { continue }
        $seen[$v] = $true
        $opts += $v
    }
    $cur = "$($b.Cuda)"
    if (-not $cur) { $cur = "auto" }
    $i = 0
    for ($j = 0; $j -lt $opts.Count; $j++) { if ($opts[$j] -eq $cur) { $i = $j } }
    $next = ($i + 1) % $opts.Count
    $b.Cuda = "$($opts[$next])"
    Save-BuildConfig $b
    $dropMsg = Update-ArchPicksForToolkit
    if ("$dropMsg") { Toast ("CUDA " + $b.Cuda + ": " + $dropMsg) }
    elseif ($b.Cuda -eq "auto") { Toast "CUDA auto: the newest toolkit that lists every ticked arch" }
    else { Toast ("CUDA " + $b.Cuda + " chosen; grey lanes need the other version") }
}

function Open-ArchList {
    $b = Get-BuildCached
    $choices = @(Get-ArchChoices (Get-SpecsCached))
    $cur = "$($b.Arch)"
    $script:ArchAuto = (-not $cur -or $cur -eq "auto")
    $script:ArchPicked = @()
    if (-not $script:ArchAuto) {
        $script:ArchPicked = @(($cur -split ';') | ForEach-Object { "$_".Trim() } | Where-Object { $_ })
    }
    $script:ArchSel = 0
    if (-not $script:ArchAuto -and $script:ArchPicked.Count -gt 0) {
        # An older build file could hold a set this picker now refuses (all
        # lanes at once). Keep the first compatible run and say what was kept.
        $bad = Get-ArchSetConflict $script:ArchPicked
        if ("$bad") {
            $keep = @()
            foreach ($p in @($script:ArchPicked)) {
                if (-not (Get-ArchPickConflict $p $keep)) { $keep += $p }
            }
            $script:ArchPicked = @($keep)
            if ($keep.Count -eq 0) { $script:ArchAuto = $true; $script:ArchPicked = @() }
            Toast ("the saved GPU list mixed CUDA 12 and 13 lanes; kept " + $(if ($keep.Count -gt 0) { ($keep -join ";") } else { "auto" }))
        }
        $firstBase = ""
        if ($script:ArchPicked.Count -gt 0) { $firstBase = (@(Get-ArchBases $script:ArchPicked[0]))[0] }
        for ($i = 0; $i -lt $choices.Count; $i++) {
            if ($firstBase -and ((@(Get-ArchBases "$($choices[$i][1])"))[0] -eq $firstBase)) { $script:ArchSel = $i }
        }
    }
    # A pinned toolkit can drop lanes the saved list still carries.
    $dropMsg = Update-ArchPicksForToolkit
    if ("$dropMsg") { Toast "$dropMsg" }
    $script:ArchPick = $true
}

function Close-ArchList { $script:ArchPick = $false }

# The picker is a checklist: one lane, several lanes, or auto. Auto is its own
# entry and never mixes with a ticked lane.
function Test-ArchPicked($choice) {
    if ([bool]$choice[3]) { return [bool]$script:ArchAuto }
    $base = (@(Get-ArchBases "$($choice[1])"))[0]
    foreach ($p in @($script:ArchPicked)) {
        if ((@(Get-ArchBases "$p"))[0] -eq $base) { return $true }
    }
    return $false
}

function Toggle-ArchPick($choice, $tk = $null) {
    if ($null -eq $script:ArchPicked) { $script:ArchPicked = @() }
    if ($tk) {
        $prob = Get-LaneToolkitProblem $tk "$($choice[1])"
        if ("$prob") { Toast "$prob"; return }
    }
    if ([bool]$choice[3]) {
        $script:ArchAuto = -not $script:ArchAuto
        if ($script:ArchAuto) { $script:ArchPicked = @() }
        return
    }
    $arch = "$($choice[1])"
    if (-not $arch) { return }
    $base = (@(Get-ArchBases $arch))[0]
    $kept = @()
    $had = $false
    foreach ($p in @($script:ArchPicked)) {
        if ((@(Get-ArchBases "$p"))[0] -eq $base) { $had = $true } else { $kept += $p }
    }
    $script:ArchAuto = $false
    if (-not $had) {
        $conflict = Get-ArchPickConflict $arch $kept
        if ("$conflict") { Toast "$conflict"; return }
        $kept += $arch
    }
    if ($kept.Count -eq 0) { $script:ArchAuto = $true }
    $script:ArchPicked = @($kept)
}

function Apply-BuildArch([string]$archText) {
    $b = Get-BuildCached
    $b.Arch = $archText
    # The CUDA version is the user's pick (or auto) and survives a lane change;
    # the generator still re-resolves, so a saved choice cannot leave a 1080 on
    # the Visual Studio generator.
    $b.Generator = "auto"
    Save-BuildConfig $b
    $plan = Get-BuildPlan (Get-SpecsCached) $b
    if ($plan.Blockers.Count -gt 0) { Toast $plan.Blockers[0] } else { Toast (Format-PlanShort $plan) }
}

function Screen-ArchList($lay) {
    $specs = Get-SpecsCached
    $choices = @(Get-ArchChoices $specs)
    if ($null -eq $script:ArchPicked) { $script:ArchPicked = @() }
    if ($null -eq $script:ArchAuto) { $script:ArchAuto = $true }
    $n = $choices.Count
    if ($script:ArchSel -ge $n) { $script:ArchSel = $n - 1 }
    if ($script:ArchSel -lt 0) { $script:ArchSel = 0 }
    $selection = "auto"
    if (-not $script:ArchAuto -and @($script:ArchPicked).Count -gt 0) { $selection = (@($script:ArchPicked) -join ";") }
    $tk = Get-BuildToolkitChoice (Get-BuildCached)
    $tkLabel = "auto"
    if ($tk) {
        $tkLabel = "$($tk.Version)"
    } else {
        $wantArch = "auto"
        if ($script:ArchAuto) {
            $wantArch = "$($specs.ArchReal)"
            if (-not $wantArch) { $wantArch = "$($specs.Arch)" }
        } elseif (@($script:ArchPicked).Count -gt 0) {
            $wantArch = (@($script:ArchPicked) -join ";")
        }
        $fit = Find-AutoBuildToolkit $wantArch
        if ($fit) { $tkLabel = "auto (" + $fit.Version + ")" } else { $tkLabel = "auto (none fits)" }
    }
    $body = New-Object System.Collections.ArrayList
    [void]$body.Add((Pad (Trunc-End ("* build for: " + $selection) ($lay.Inner - $script:Gutter))))
    $tkTail = "   auto takes the newest CUDA that fits"
    if ($tk) { $tkTail = "   K changes it   grey lanes need another CUDA" }
    [void]$body.Add((Pad (Trunc-End ("  CUDA " + $tkLabel + $tkTail) ($lay.Inner - $script:Gutter))))
    [void]$body.Add("")
    $cols = 2
    if (-not $lay.Medium) { $cols = 1 }
    $colW = [int][Math]::Floor([Math]::Max(20, $lay.Inner - $script:Gutter) / $cols)
    $rows = [int][Math]::Ceiling($n / $cols)
    $rowSel = [int][Math]::Floor($script:ArchSel / $cols)
    $room = [Math]::Max(1, $lay.Body - 5)
    $first = Win-Start $rowSel $room $rows
    $last = [Math]::Min($rows, $first + $room)
    for ($r = $first; $r -lt $last; $r++) {
        $line = ""
        for ($c = 0; $c -lt $cols; $c++) {
            $i = $r * $cols + $c
            if ($i -ge $n) { continue }
            $ch = $choices[$i]
            $box = "[ ]"
            if (Test-ArchPicked $ch) { $box = "[x]" }
            $prob = ""
            if ($tk) { $prob = Get-LaneToolkitProblem $tk "$($ch[1])" }
            $plain = "  " + $box + " " + (PadT "$($ch[0])" 25) + " " + "$($ch[1])"
            if ("$prob") {
                $need = "needs 12"
                if ((Get-ArchCudaGroup "$($ch[1])") -ne "12") { $need = "needs 13" }
                $plain += "  " + $need
            }
            $plain = Trunc-End $plain $colW
            $padded = PadT $plain $colW
            if ($i -eq $script:ArchSel) { $line += (C $script:Accent $padded) }
            elseif ("$prob") { $line += (C $script:Dim $padded) }
            else { $line += (C $script:Text $padded) }
        }
        [void]$body.Add((Pad $line.TrimEnd()))
    }
    if ($rows -gt $room) { [void]$body.Add((Pad (Mute (Win-Label $first $room $rows)))) }
    while ($body.Count -lt ($lay.Body - 1)) { [void]$body.Add("") }
    $ch = $choices[$script:ArchSel]
    $note = "$($ch[0])  $($ch[1])"
    $selProb = ""
    if ($tk) { $selProb = Get-LaneToolkitProblem $tk "$($ch[1])" }
    if ("$selProb") { $note = "$($ch[0])  " + $selProb }
    elseif ("$($ch[2])") { $note += "  $($ch[2])" }
    $drift = Get-GpuLaneToolkitDrift "$($ch[1])"
    if ($drift) { $note += "   " + $drift }
    [void]$body.Add((Pad (C $script:Dim (Trunc-End (One-Line $note) ($lay.Inner - $script:Gutter)))))
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    return @{ Body = @($body); Hint = (Get-ScreenHints "ArchList" $lay.Inner); Title = "GPU architecture" }
}

function Handle-ArchListKey($k) {
    $kn = $k.Key.ToString()
    $kc = Get-KeyChar $k
    $choices = @(Get-ArchChoices (Get-SpecsCached))
    $n = $choices.Count
    if ($null -eq $script:ArchPicked) { $script:ArchPicked = @() }
    if ($null -eq $script:ArchAuto) { $script:ArchAuto = $true }
    if ($script:ArchSel -ge $n) { $script:ArchSel = $n - 1 }
    if ($script:ArchSel -lt 0) { $script:ArchSel = 0 }
    if ($kn -eq "Escape") { Close-ArchList; return $true }
    if ($kc -eq "K") { Step-ArchToolkit; return $true }
    $tk = Get-BuildToolkitChoice (Get-BuildCached)
    if ($kn -eq "Backspace") {
        if (Test-ArchPicked $choices[$script:ArchSel]) { Toggle-ArchPick $choices[$script:ArchSel] }
        return $true
    }
    $cols = 2
    if (-not $script:Lay.Medium) { $cols = 1 }
    $page = [Math]::Max(1, $script:Lay.Body - 5) * $cols
    if ($kn -eq "UpArrow" -or $kc -eq "W") { $script:ArchSel = [Math]::Max(0, $script:ArchSel - $cols); return $true }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { $script:ArchSel = [Math]::Min($n - 1, $script:ArchSel + $cols); return $true }
    if ($kn -eq "LeftArrow" -or $kc -eq "A") { $script:ArchSel = [Math]::Max(0, $script:ArchSel - 1); return $true }
    if ($kn -eq "RightArrow" -or $kc -eq "D") { $script:ArchSel = [Math]::Min($n - 1, $script:ArchSel + 1); return $true }
    if ($kn -eq "PageUp") { $script:ArchSel = [Math]::Max(0, $script:ArchSel - $page); return $true }
    if ($kn -eq "PageDown") { $script:ArchSel = [Math]::Min($n - 1, $script:ArchSel + $page); return $true }
    if ($kn -eq "Home") { $script:ArchSel = 0; return $true }
    if ($kn -eq "End") { $script:ArchSel = $n - 1; return $true }
    if ($kn -eq "Spacebar") { Toggle-ArchPick $choices[$script:ArchSel] $tk; return $true }
    if ($kn -eq "Enter") {
        $arch = "auto"
        if (-not $script:ArchAuto -and @($script:ArchPicked).Count -gt 0) {
            $bad = Get-ArchSetConflict $script:ArchPicked
            if ("$bad") { Toast "$bad"; return $true }
            if ($tk) {
                foreach ($p in @($script:ArchPicked)) {
                    $prob = Get-LaneToolkitProblem $tk $p
                    if ("$prob") { Toast "$prob"; return $true }
                }
            }
            $arch = (@($script:ArchPicked) -join ';')
        } elseif ($script:ArchAuto -and $tk) {
            $specs = Get-SpecsCached
            $card = "$($specs.ArchReal)"; if (-not $card) { $card = "$($specs.Arch)" }
            $prob = Get-LaneToolkitProblem $tk $card
            if ("$prob") { Toast "$prob"; return $true }
        }
        $script:ArchPick = $false
        Apply-BuildArch $arch
        $script:Tab = "Build"
        $script:Mode = "tab"
        return $true
    }
    return $false
}

# The CPU picker. Same checklist as the GPU one: one floor, several floors (the
# build uses the oldest, so the engine runs on all of them), or auto.
function Open-IsaList {
    if (-not (Test-LabX86Host)) {
        Toast "a CPU instruction floor is an x86 setting; this ARM host builds native code"
        return
    }
    $b = Get-BuildCached
    $plan = Get-BuildPlan (Get-SpecsCached) $b
    $choices = @(Get-IsaChoices $plan)
    $cur = "$($b.Isa)"
    if (-not $cur) { $cur = "auto" }
    $script:IsaAuto = ($cur -eq "auto")
    $script:IsaPicked = @()
    if (-not $script:IsaAuto) {
        $script:IsaPicked = @(($cur -split ';') | ForEach-Object { "$_".Trim().ToLowerInvariant() } | Where-Object { $_ })
    }
    $script:IsaSel = 0
    if (-not $script:IsaAuto -and @($script:IsaPicked).Count -gt 0) {
        for ($i = 0; $i -lt $choices.Count; $i++) {
            if ("$($choices[$i][1])" -eq "$($script:IsaPicked[0])") { $script:IsaSel = $i }
        }
    }
    $script:IsaPick = $true
}

function Close-IsaList { $script:IsaPick = $false }

function Test-IsaPicked($choice) {
    if ([bool]$choice[3]) { return [bool]$script:IsaAuto }
    foreach ($p in @($script:IsaPicked)) { if ("$p" -eq "$($choice[1])") { return $true } }
    return $false
}

function Toggle-IsaPick($choice) {
    if ($null -eq $script:IsaPicked) { $script:IsaPicked = @() }
    if ([bool]$choice[3]) {
        $script:IsaAuto = -not $script:IsaAuto
        if ($script:IsaAuto) { $script:IsaPicked = @() }
        return
    }
    $val = "$($choice[1])"
    if (-not $val) { return }
    $kept = @()
    $had = $false
    foreach ($p in @($script:IsaPicked)) {
        if ("$p" -eq $val) { $had = $true } else { $kept += $p }
    }
    $script:IsaAuto = $false
    if (-not $had) { $kept += $val }
    if ($kept.Count -eq 0) { $script:IsaAuto = $true }
    $script:IsaPicked = @($kept)
}

function Apply-BuildIsa([string]$isaText) {
    $b = Get-BuildCached
    $b.Isa = $isaText
    Save-BuildConfig $b
    $plan = Get-BuildPlan (Get-SpecsCached) $b
    $note = "CPU floor " + (Get-IsaFloorLabel "$($plan.Isa)")
    if ($plan.IsaFloor) { $note += ": the build uses STRATA_ISA_FLOOR=" + $plan.IsaFloor }
    else { $note = "CPU floor follows this CPU: native " + (Get-IsaFloorLabel "$($plan.Isa)") }
    Toast $note
}

function Screen-IsaList($lay) {
    $plan = Get-BuildPlan (Get-SpecsCached) (Get-BuildCached)
    $choices = @(Get-IsaChoices $plan)
    if ($null -eq $script:IsaPicked) { $script:IsaPicked = @() }
    if ($null -eq $script:IsaAuto) { $script:IsaAuto = $true }
    $n = $choices.Count
    if ($script:IsaSel -ge $n) { $script:IsaSel = $n - 1 }
    if ($script:IsaSel -lt 0) { $script:IsaSel = 0 }
    $selection = "auto (native " + (Get-IsaFloorLabel (Get-LabCpuIsa)) + ")"
    if (-not $script:IsaAuto -and @($script:IsaPicked).Count -gt 0) {
        $selection = (@($script:IsaPicked) -join ";")
    }
    $body = New-Object System.Collections.ArrayList
    [void]$body.Add((Pad ("* build for: " + $selection + "   a/d w/s move, space ticks, backspace unticks, enter applies")))
    [void]$body.Add("")
    $cols = 2
    if (-not $lay.Medium) { $cols = 1 }
    $colW = [int][Math]::Floor([Math]::Max(20, $lay.Inner - $script:Gutter) / $cols)
    $rows = [int][Math]::Ceiling($n / $cols)
    $rowSel = [int][Math]::Floor($script:IsaSel / $cols)
    $room = [Math]::Max(1, $lay.Body - 4)
    $first = Win-Start $rowSel $room $rows
    $last = [Math]::Min($rows, $first + $room)
    for ($r = $first; $r -lt $last; $r++) {
        $line = ""
        for ($c = 0; $c -lt $cols; $c++) {
            $i = $r * $cols + $c
            if ($i -ge $n) { continue }
            $ch = $choices[$i]
            $box = "[ ]"
            if (Test-IsaPicked $ch) { $box = "[x]" }
            $plain = "  " + $box + " " + (PadT "$($ch[0])" 25) + " " + "$($ch[1])"
            $plain = Trunc-End $plain $colW
            $padded = PadT $plain $colW
            if ($i -eq $script:IsaSel) { $line += (C $script:Accent $padded) }
            else { $line += (C $script:Text $padded) }
        }
        [void]$body.Add((Pad $line.TrimEnd()))
    }
    if ($rows -gt $room) { [void]$body.Add((Pad (Mute (Win-Label $first $room $rows)))) }
    while ($body.Count -lt ($lay.Body - 1)) { [void]$body.Add("") }
    $ch = $choices[$script:IsaSel]
    $note = "$($ch[0])  " + $(if ([bool]$ch[3]) { "native on this CPU (" + (Get-IsaFloorLabel (Get-LabCpuIsa)) + ")" } else { "build floor " + (Get-IsaFloorLabel "$($ch[1])") + " (STRATA_ISA_FLOOR=" + $ch[1] + ")" })
    if ("$($ch[2])") { $note += "  -  $($ch[2])" }
    [void]$body.Add((Pad (C $script:Dim (Trunc-End (One-Line $note) ($lay.Inner - $script:Gutter)))))
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    return @{ Body = @($body); Hint = (Get-ScreenHints "IsaList" $lay.Inner); Title = "CPU instruction set" }
}

function Handle-IsaListKey($k) {
    $kn = $k.Key.ToString()
    $kc = Get-KeyChar $k
    $plan = Get-BuildPlan (Get-SpecsCached) (Get-BuildCached)
    $choices = @(Get-IsaChoices $plan)
    $n = $choices.Count
    if ($null -eq $script:IsaPicked) { $script:IsaPicked = @() }
    if ($null -eq $script:IsaAuto) { $script:IsaAuto = $true }
    if ($script:IsaSel -ge $n) { $script:IsaSel = $n - 1 }
    if ($script:IsaSel -lt 0) { $script:IsaSel = 0 }
    if ($kn -eq "Escape") { Close-IsaList; return $true }
    if ($kn -eq "Backspace") {
        if (Test-IsaPicked $choices[$script:IsaSel]) { Toggle-IsaPick $choices[$script:IsaSel] }
        return $true
    }
    $cols = 2
    if (-not $script:Lay.Medium) { $cols = 1 }
    $page = [Math]::Max(1, $script:Lay.Body - 5) * $cols
    if ($kn -eq "UpArrow" -or $kc -eq "W") { $script:IsaSel = [Math]::Max(0, $script:IsaSel - $cols); return $true }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { $script:IsaSel = [Math]::Min($n - 1, $script:IsaSel + $cols); return $true }
    if ($kn -eq "LeftArrow" -or $kc -eq "A") { $script:IsaSel = [Math]::Max(0, $script:IsaSel - 1); return $true }
    if ($kn -eq "RightArrow" -or $kc -eq "D") { $script:IsaSel = [Math]::Min($n - 1, $script:IsaSel + 1); return $true }
    if ($kn -eq "PageUp") { $script:IsaSel = [Math]::Max(0, $script:IsaSel - $page); return $true }
    if ($kn -eq "PageDown") { $script:IsaSel = [Math]::Min($n - 1, $script:IsaSel + $page); return $true }
    if ($kn -eq "Home") { $script:IsaSel = 0; return $true }
    if ($kn -eq "End") { $script:IsaSel = $n - 1; return $true }
    if ($kn -eq "Spacebar") { Toggle-IsaPick $choices[$script:IsaSel]; return $true }
    if ($kn -eq "Enter") {
        $isa = "auto"
        if (-not $script:IsaAuto -and @($script:IsaPicked).Count -gt 0) { $isa = (@($script:IsaPicked) -join ';') }
        $script:IsaPick = $false
        Apply-BuildIsa $isa
        $script:Tab = "Build"
        $script:Mode = "tab"
        return $true
    }
    return $false
}


function Get-PresetProblem($arch) {
    if ($null -eq $script:PresetProblemCache) { $script:PresetProblemCache = @{} }
    $key = "$arch"
    if ($script:PresetProblemCache.ContainsKey($key)) { return $script:PresetProblemCache[$key] }
    $res = ""
    $bases = @(Get-ArchBases $arch)
    if ($bases.Count -eq 0) {
        $res = "this PC reports no compute capability"
    } else {
        $ok = $false
        foreach ($t in @(Get-CudaToolkits)) {
            if ((Test-CudaToolkit $t $bases).Ok) { $ok = $true; break }
        }
        if (-not $ok) {
            $min = ($bases | Measure-Object -Minimum).Minimum
            if ($min -lt 75) { $res = ("needs CUDA 12.x, and no installed toolkit builds sm_" + $min) }
            else { $res = ("needs a CUDA toolkit with sm_" + $min) }
        }
    }
    $script:PresetProblemCache[$key] = $res
    return $res
}

# The plan reads disk state that does not change while the lab runs: the
# toolkits, the CUDA build customisations Visual Studio carries, and the
# folder's CMakeCache. It is resolved once per signature, not once per frame.
# The signature is every build setting, this PC's GPU and compute capability,
# the toolkits found with their versions, and the VS CUDA targets list. The
# blocker list comes from the same resolved state, so it is read with the plan:
# the checks behind it start processes, and its VS answer is already cached for
# the session by Test-VsCppTools.
function Get-BuildPlanSignature($specs, $b) {
    $tks = @(Get-CudaToolkits)
    $tkText = ""
    foreach ($t in $tks) { $tkText += ("\t" + "$($t.Version)" + "\t" + "$($t.Path)") }
    $vsText = (@(Get-VsCudaTargets) -join ",")
    return (@(
        "$($b.Arch)", "$($b.Jobs)", "$($b.Cuda)", "$($b.Generator)", "$($b.Sm60)",
        "$($b.Dir)", "$($b.Vision)", "$($b.Extra)", "$($b.Isa)",
        "$($specs.GPU)", "$($specs.CC)",
        ("tk=" + $tks.Count + $tkText), ("vs=" + $vsText)
    ) -join "`n")
}

function Get-BuildPageState($specs, $b) {
    $sig = Get-BuildPlanSignature $specs $b
    if ($null -ne $script:BuildPageState -and $script:BuildPageSig -eq $sig) { return $script:BuildPageState }
    $plan = Get-BuildPlan $specs $b
    $state = @{ Plan = $plan; Blockers = @(Get-BuildBlockers $specs $b) }
    $script:BuildPageState = $state
    $script:BuildPageSig = $sig
    return $state
}

function Get-ToolkitOptions($b) {
    # Only toolkits that can build the arch now in the setting. Offering one
    # that cannot would be a build that stops at the configure step.
    $bases = @(Get-ArchBases "$($b.Arch)")
    $opts = @("auto")
    foreach ($t in @(Get-CudaToolkits)) {
        if ((Test-CudaToolkit $t $bases).Ok) { $opts += "$($t.Version)" }
    }
    return @($opts)
}

function Format-PlanShort($plan) {
    $tk = "no toolkit"
    if ($plan.Toolkit) { $tk = "CUDA " + $plan.Toolkit.Version }
    return ("arch " + $plan.Arch + ", " + $tk + ", " + $plan.Generator)
}

function Screen-Build($lay) {
    $specs = Get-SpecsCached
    $b = Get-BuildCached
    $state = Get-BuildPageState $specs $b
    $plan = $state.Plan
    $blockers = @($state.Blockers)
    $body = New-Object System.Collections.ArrayList

    [void]$body.Add((Section "THIS PC"))
    [void]$body.Add((Field "GPU" ((C $script:Text $specs.GPU) + (Mute ("   compute " + $specs.CC)))))
    [void]$body.Add((Field "CPU" ((C $script:Text $specs.CPU) + (Mute ("   " + $specs.Cores + " cores / " + $specs.Threads + " threads   " + $specs.RAM + " GB")))))
    if ($blockers.Count -gt 0) {
        foreach ($x in $blockers) { [void]$body.Add((Pad (C $script:Bad ("STOP  " + $x)))) }
    } else {
        [void]$body.Add((Field "tools" (C $script:Ok "cmake, nvcc and the NVIDIA card look ready")))
    }

    [void]$body.Add("")
    [void]$body.Add((Section "ENGINE"))
    $cache = Join-Path $plan.Dir "CMakeCache.txt"
    $cfg = "new folder"
    if (Test-Path $cache) {
        # "Configured" is only meaningful with these settings: a settings change
        # recompiles every CUDA unit, and the cost line below says so.
        if (Test-BuildConfigured $plan) { $cfg = "configured" }
        elseif (Test-Path (Join-Path $plan.Dir "strata-configure.txt")) { $cfg = "configured, other settings" }
        else { $cfg = "configured earlier" }
    }
    [void]$body.Add((Field "dir" ((C $script:Warn $plan.DirName) + (Mute ("   " + $cfg)))))
    if (Test-Path $script:Engine) {
        $e = Get-Item $script:Engine
        [void]$body.Add((Field "installed" ((C $script:Ok $script:EngineRel) + (Mute ("   " + [math]::Round($e.Length / 1MB, 1) + " MB   built " + $e.LastWriteTime.ToString("dd MMM HH:mm"))))))
    } else {
        [void]$body.Add((Field "installed" (C $script:Bad "not built yet")))
    }
    $pic = "off"
    if ($b.Vision -eq "1") { $pic = "on" }
    $picLine = (C $script:Muted $pic)
    if (-not (Test-LabWindows)) {
        # The picture encoder is a Windows program in this tree; the build skips it.
        $picLine = (C $script:Muted "Windows only")
    } elseif ($b.Vision -eq "1") {
        if (Test-Path $script:VisionExe) { $picLine = (C $script:Ok "ready") } else { $picLine = (C $script:Warn "builds with the engine") }
    }
    [void]$body.Add((Field "pictures" $picLine))
    # Where this build lands, before B or O is pressed. A save build leaves this
    # PC's engine alone; an install build replaces it.
    $installNote = "$($plan.InstallNote)"
    if ($installNote) {
        $noteCol = $script:Ok
        if ("$($plan.InstallMode)" -eq "save") { $noteCol = $script:Warn }
        $noteRoom = [Math]::Max(16, (Field-Room $lay.Inner))
        [void]$body.Add((Field "install" (C $noteCol (Trunc-End (One-Line $installNote) $noteRoom))))
    }

    [void]$body.Add("")
    [void]$body.Add((Section "BUILD SETTINGS"))
    # One line. The system resolves the card; the picker is for a wrong guess or
    # another PC. A manual list, as 86;89, still works through C.
    $archLabel = "$($b.Arch)"
    if (-not $archLabel -or $archLabel -eq "auto") { $archLabel = "auto (" + $plan.Arch + ")" }
    else { $archLabel = "manual (" + $archLabel + ")" }
    [void]$body.Add((Field "gpu" ((C $script:Text $archLabel) + (Mute "   P picks, C types"))))
    $tkText = C $script:Text "$($b.Cuda)"
    $tkTail = "   K changes it"
    if (-not $plan.Toolkit) { $tkText = (C $script:Bad "$($b.Cuda)") }
    elseif ("$($b.Cuda)" -eq "auto") { $tkTail = (Mute ("   uses CUDA " + $plan.Toolkit.Version + "   K changes it")) }
    else { $tkTail = (Mute ("   K changes it")) }
    [void]$body.Add((Field "toolkit" ($tkText + $tkTail)))
    if ($plan.Toolkit) {
        $room = [Math]::Max(24, (Field-Room $lay.Inner))
        [void]$body.Add((Field "cuda path" (C $script:Log (Trunc-Path $plan.Toolkit.Path $room))))
    }
    $genTail = "   G changes it"
    if ("$($b.Generator)" -eq "auto") { $genTail = (Mute ("   resolves to " + $plan.Generator + "   G changes it")) }
    [void]$body.Add((Field "generator" ((C $script:Text "$($b.Generator)") + $genTail)))
    # The Pascal/Volta code is not a setting: the arch list decides it. A card
    # below 7.5 always gets it, and the page says so under the lane list.
    if ($plan.NeedsSm60) {
        [void]$body.Add((Field "pascal code" ((C $script:Text "on") + (Mute "   added by the arch below 7.5"))))
    }
    [void]$body.Add((Field "jobs" ((C $script:Text $b.Jobs) + (Mute "   J changes it"))))
    $dirTail = "   F changes it"
    if ($plan.DirAuto) { $dirTail = (Mute "   follows the lane   F changes it") }
    [void]$body.Add((Field "folder" ((C $script:Text $plan.DirName) + $dirTail)))
    $exText = "$($b.Extra)"
    if (-not $exText -or $exText.Trim() -eq "-") { $exText = "(none)" }
    [void]$body.Add((Field "extra" ((C $script:Log $exText) + (Mute "   E changes it, - clears"))))
    foreach ($n in @($plan.Notes)) { Add-BuildCmd $body "note" $n $lay.Inner }

    [void]$body.Add("")
    # Both lists are on the page, the way the old arch table was. The card row
    # marks what this engine carries; a second ticked lane builds it into the
    # same binary.
    [void]$body.Add((Section "GPU LANES"))
    $archChoices = @(Get-ArchChoices $specs)
    $archTexts = @()
    $archMarks = @()
    $curArch = "$($b.Arch)"
    $archAuto = (-not $curArch -or $curArch -eq "auto")
    $curArchList = @(($curArch -split ';') | ForEach-Object { "$_".Trim() } | Where-Object { $_ })
    foreach ($c in $archChoices) {
        $archTexts += ((PadT "$($c[0])" 28) + "$($c[1])")
        $on = $false
        if ([bool]$c[3]) { $on = $archAuto }
        else {
            foreach ($p in $curArchList) {
                if ((@(Get-ArchBases $p))[0] -eq (@(Get-ArchBases "$($c[1])"))[0]) { $on = $true }
            }
        }
        $archMarks += $on
    }
    Add-ChoiceGrid $body $lay $archTexts $archMarks
    [void]$body.Add((Pad (Mute "P opens the picker: space ticks, backspace unticks, enter applies")))

    [void]$body.Add("")
    [void]$body.Add((Section "CPU INSTRUCTION SET"))
    $isaChoices = @(Get-IsaChoices $plan)
    $isaTexts = @()
    $isaMarks = @()
    $x86Host = Test-LabX86Host
    $isaCur = "$($b.Isa)"
    if (-not $isaCur) { $isaCur = "auto" }
    $isaAuto = ($isaCur -eq "auto")
    $isaList = @(($isaCur -split ';') | ForEach-Object { "$_".Trim().ToLowerInvariant() } | Where-Object { $_ })
    $isaShort = @{ avx512 = "x86-64-v4: F/CD/BW/DQ/VL, 2017+"; avx2 = "x86-64-v3 minus BMI1, 2013+"
                   avx = "SSE4.2 + AVX, no FMA, 2011"; none = "SSE4.2, 2008+" }
    foreach ($c in $isaChoices) {
        if ([bool]$c[3]) {
            $isaTexts += ((PadT "This CPU" 12) + "auto - native " + (Get-IsaFloorLabel (Get-LabCpuIsa)))
        } else {
            $isaTexts += ((PadT "$($c[0])" 12) + "$($isaShort["$($c[1])"])")
        }
        $on = $false
        if ([bool]$c[3]) { $on = $isaAuto }
        elseif ($isaList -contains "$($c[1])") { $on = $true }
        $isaMarks += $on
    }
    if (-not $x86Host) {
        [void]$body.Add((Pad (C $script:Text ("build: native for this ARM host; a CPU instruction floor is an x86 setting and is not offered."))))
    } else {
        Add-ChoiceGrid $body $lay $isaTexts $isaMarks
        # What the ticks resolved to, in one line: "none" alone reads as "nothing".
        $isaOut = "build: native for this CPU (" + (Get-IsaFloorLabel "$($plan.Isa)") + "), ggml native on"
        if ("$($plan.IsaFloor)") {
            $fl = Get-IsaFloorLabel "$($plan.IsaFloor)"
            if ($plan.IsaAuto) {
                $isaOut = "build: " + $fl + ", because this CPU has no AVX2; ggml native off"
            } else {
                $from = @(@($plan.IsaPicked) | ForEach-Object { Get-IsaFloorLabel "$_" }) -join " + "
                $isaOut = "build: " + $fl + " (oldest of " + $from + "); ggml native off"
            }
        }
        [void]$body.Add((Pad (C $script:Text $isaOut)))
        [void]$body.Add((Pad (Mute "I opens the picker: tick several to build for the oldest, so one engine runs on all")))
    }

    [void]$body.Add("")
    # Say what this build will cost, from the folder's own state: a configure
    # rewrites a header every CUDA unit includes, so a settings change costs a
    # full CUDA recompile while an unchanged build costs seconds.
    $cost = "The first build fetches about 36 MB of llama.cpp once, then compiles every CUDA unit: minutes."
    if (Test-Path $cache) {
        if (Test-BuildConfigured $plan) { $cost = "These settings are already configured: a build with no source change takes seconds." }
        else { $cost = "These settings are new: every CUDA unit recompiles, about five minutes on this PC." }
    }
    [void]$body.Add((Pad (Mute $cost)))

    [void]$body.Add("")
    [void]$body.Add((Section "EXACT COMMANDS"))
    $confText = (Join-Args $plan.Configure).Replace($Root, ".")
    $buildText = (Join-Args $plan.Build).Replace($Root, ".")
    $exeText = $plan.Exe.Replace($Root, ".")
    Add-BuildCmd $body "configure" $confText $lay.Inner
    Add-BuildCmd $body "build" $buildText $lay.Inner
    Add-BuildCmd $body "exe" $exeText $lay.Inner
    $cpuNote = "GGML_NATIVE=ON: the build uses this CPU's own instruction set."
    if ("$($plan.IsaFloor)") { $cpuNote = ("CPU floor " + (Get-IsaFloorLabel "$($plan.IsaFloor)") + " (STRATA_ISA_FLOOR=" + $plan.IsaFloor + "): ggml and the kernels build for it, not for this CPU.") }
    [void]$body.Add((Pad (Mute $cpuNote)))

    $lines = @($body)
    $maxOff = [Math]::Max(0, $lines.Count - $lay.Body)
    if ($script:BuildOff -gt $maxOff) { $script:BuildOff = $maxOff }
    if ($script:BuildOff -lt 0) { $script:BuildOff = 0 }
    $pos = ""
    if ($maxOff -gt 0) { $pos = ("   " + [Math]::Round(100 * $script:BuildOff / $maxOff) + "% down") }
    if ($pos -and $script:BuildOff -gt 0) { $lines[0] = "$($lines[0])" + (Mute $pos) }
    if ($script:BuildOff -gt 0) { $lines = @($lines[$script:BuildOff..($lines.Count - 1)]) }
    if ($lines.Count -gt $lay.Body) { $lines = @($lines[0..($lay.Body - 1)]) }
    $body = New-Object System.Collections.ArrayList
    foreach ($l in $lines) { [void]$body.Add($l) }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = ""
    $hintKey = "$($lay.Inner)"
    if ($script:BuildHintKey -eq $hintKey -and $script:BuildHint) { $hint = $script:BuildHint }
    else {
        # The hint line depends on the width only: the key map is fixed for the
        # session, so one build per width is enough.
        $hint = (Get-ScreenHints "Build" $lay.Inner)
        $script:BuildHintKey = $hintKey
        $script:BuildHint = $hint
    }
    return @{ Body = @($body); Hint = $hint; Title = "Build" }
}

# The engine page owns the update flow and is loaded after this file, so the
# call resolves at run time. Only U is wired here.
function Invoke-BuildEngineUpdate {
    if (Get-Command Use-EngineActions -ErrorAction SilentlyContinue) {
        [void](Use-EngineActions "U")
        return
    }
    Toast "the engine update is not available in this lab build"
}

function Handle-BuildKey($k) {
    $kc = Get-KeyChar $k
    $b = Get-BuildCached
    $specs = Get-SpecsCached
    $kn = $k.Key.ToString()
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:BuildOff -gt 0) { $script:BuildOff--; return $true }; return $false }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { $script:BuildOff++; return $true }
    $page = [Math]::Max(1, $script:Lay.Body - 1)
    if ($kn -eq "PageUp") { $script:BuildOff = [Math]::Max(0, $script:BuildOff - $page); return $true }
    if ($kn -eq "PageDown") { $script:BuildOff += $page; return $true }
    if ($kn -eq "Home") { $script:BuildOff = 0; return $true }
    if ($kn -eq "End") { $script:BuildOff = 9999; return $true }
    if ($kn -eq "Enter") {
        if (Test-Path $script:Engine) {
            $script:Tab = "Launchers"
            Toast "pick a model and press Enter to start it"
        } else {
            Request-TunedBuild
        }
        return $true
    }
    if ($kc -eq "B") {
        # A running task owns the screen, not a second build.
        if ($script:Task -and -not $script:Task.Done) { $script:Mode = "task"; return $true }
        $ask = "build the engine now? only changed files compile"
        $bp = Get-BuildPlan $specs $b
        if (-not (Test-BuildConfigured $bp)) { $ask = "build the engine now? these settings are new, so every CUDA unit recompiles: about five minutes here" }
        $script:Confirm = @{ Text = $ask; Kind = "build-plain" }
        return $true
    }
    if ($kc -eq "O") { Request-TunedBuild; return $true }
    if ($kc -eq "X") { Request-Clean; return $true }
    if ($kc -eq "N") { Request-NewBuild; return $true }
    if ($kc -eq "V") {
        if (-not (Test-LabWindows)) { Toast "the picture encoder is Windows only; the engine builds without it"; return $true }
        if ($b.Vision -eq "1") { $b.Vision = "0" } else { $b.Vision = "1" }
        Save-BuildConfig $b
        return $true
    }
    if ($kc -eq "C") { $script:Edit = @{ Prompt = "CUDA arch"; Value = $b.Arch; Kind = "build"; Key = "Arch"; Model = $null }; return $true }
    if ($kc -eq "J") { $script:Edit = @{ Prompt = "parallel jobs"; Value = $b.Jobs; Kind = "build"; Key = "Jobs"; Model = $null }; return $true }
    if ($kc -eq "F") { $script:Edit = @{ Prompt = "build folder"; Value = $b.Dir; Kind = "build"; Key = "Dir"; Model = $null }; return $true }
    if ($kc -eq "E") { $script:Edit = @{ Prompt = "extra CMake args (- clears)"; Value = $b.Extra; Kind = "build"; Key = "Extra"; Model = $null }; return $true }
    if ($kc -eq "U") { Invoke-BuildEngineUpdate; return $true }
    if ($kc -eq "R") { [void](Restart-RunningModel); return $true }
    if ($kc -eq "L") { Open-EngineList; return $true }
    if ($kc -eq "K") {
        $opts = @(Get-ToolkitOptions $b)
        $cur = "$($b.Cuda)"
        if (-not $cur) { $cur = "auto" }
        $i = [Array]::IndexOf($opts, $cur)
        $b.Cuda = "$($opts[($i + 1) % $opts.Count])"
        Save-BuildConfig $b
        if ($opts.Count -le 1) { Toast ("only auto: no installed toolkit can build arch " + $b.Arch) }
        elseif ($b.Cuda -eq "auto") { Toast "CUDA toolkit auto: the newest one that can build the arch" }
        else { Toast ("CUDA toolkit " + $b.Cuda) }
        return $true
    }
    if ($kc -eq "G") {
        $cycle = @("auto", "vs", "ninja")
        $cur = "$($b.Generator)"
        $i = [Array]::IndexOf($cycle, $cur)
        $b.Generator = "$($cycle[($i + 1) % $cycle.Count])"
        Save-BuildConfig $b
        $plan = Get-BuildPlan $specs $b
        if ($plan.Blockers.Count -gt 0) { Toast $plan.Blockers[0] } else { Toast ("generator " + $plan.Generator) }
        return $true
    }
    if ($kc -eq "I") { Open-IsaList; return $true }
    if ($kc -eq "P") { Open-ArchList; return $true }
    return $false
}

function Request-Build {
    Start-CmakeTask $Root "Building the engine"
}

function Request-TunedBuild {
    $specs = Get-SpecsCached
    $b = Get-BuildCached
    $t = Get-TunedBuild $specs
    if (-not $t.Arch) { Toast "this PC did not report a compute capability; press C and set the arch"; return }
    # Resolve the whole plan before the question, so a build that cannot succeed
    # is a toast, never a configure that stops.
    $probe = [ordered]@{ Arch = $t.Arch; Jobs = $t.Jobs; Dir = $b.Dir; Vision = $b.Vision
                         Cuda = "auto"; Generator = "auto"; Sm60 = "auto"; Extra = $b.Extra; Isa = $b.Isa }
    $plan = Get-BuildPlan $specs $probe
    if ($plan.Blockers.Count -gt 0) { Toast $plan.Blockers[0]; return }
    $bb = $b
    $tt = $t
    $pp = $plan
    $act = {
        $bb.Arch = $tt.Arch
        $bb.Jobs = $tt.Jobs
        $bb.Cuda = $tt.Cuda
        $bb.Generator = $tt.Generator
        $bb.Sm60 = $tt.Sm60
        Save-BuildConfig $bb
        Toast ("tuned build: " + (Format-PlanShort $pp))
        Start-CmakeTask $Root "Building a tuned engine"
    }.GetNewClosure()
    $have = Test-Path $script:Engine
    $ask = "build an engine tuned for this PC now? it fetches 36 MB once and compiles every CUDA unit: minutes"
    if ($have) {
        $ask = "build an engine tuned for this PC now? it recompiles every CUDA unit: about five minutes here"
        if (Test-BuildConfigured $pp) { $ask = "build now? these settings are already configured, so only changed files compile" }
    }
    $script:Confirm = @{ Text = $ask; Yes = $act }
}

function Request-NewBuild {
    $b = Get-BuildCached
    $specs = Get-SpecsCached
    $plan = Get-BuildPlan $specs $b
    # Nothing is deleted on a plan that cannot build: the folder is this lane's.
    if ($plan.Blockers.Count -gt 0) { Toast $plan.Blockers[0]; return }
    $dir = $plan.Dir
    $act = {
        if (Test-Path $dir) { Remove-Item $dir -Recurse -Force }
        Start-CmakeTask $Root "Building a new engine"
    }.GetNewClosure()
    $script:Confirm = @{ Text = ("delete build folder " + $dir + " first, then build again from the start? it holds build files only; the engine and your settings stay"); Yes = $act }
}

function Request-Clean {
    $b = Get-BuildCached
    $specs = Get-SpecsCached
    # The plan names the folder for the generator and toolkit in use now, so a
    # Pascal clean can never touch the RTX build folder.
    $plan = Get-BuildPlan $specs $b
    $dir = $plan.Dir
    if (-not (Test-Path $dir)) { Toast ("nothing to clean: " + $plan.DirName + " does not exist"); return }
    if (-not (Test-Path (Join-Path $dir "CMakeCache.txt"))) { Toast ("that folder is not a cmake build folder: " + $plan.DirName); return }
    $mb = [math]::Round((Get-ChildItem $dir -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum / 1MB, 0)
    $act = { Remove-Item $dir -Recurse -Force; Toast ("build folder removed: " + $plan.DirName) }.GetNewClosure()
    $script:Confirm = @{ Text = ("delete build folder " + $dir + " (" + $mb + " MB)? it holds build files only; the engine and your settings stay"); Yes = $act }
}
