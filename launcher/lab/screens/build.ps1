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

# Every lane the engine builds for, in one list. Entry 1 is always this card and
# resolves its own arch, so the common case is two key presses: p, Enter.
function Get-ArchChoices($specs) {
    $card = "$($specs.ArchReal)"
    if (-not $card) { $card = "$($specs.Arch)" }
    $me = "Current GPU (auto resolve)"
    if ("$($specs.GPU)") { $me = "Current GPU: $($specs.GPU)" }
    $meNote = "this card"
    if ($card) { $meNote = "this card, arch $card" }
    return @(
        @("1", $me, $card, $meNote),
        @("2", "Pascal P100", "60-real", "CUDA 12.x only"),
        @("3", "Pascal GTX 10", "61-real", "CUDA 12.x only"),
        @("4", "Volta V100", "70-real", "CUDA 12.x only"),
        @("5", "Jetson Xavier", "72-real", "aarch64, build on the device"),
        @("6", "Turing GTX 16 / RTX 20", "75-real", ""),
        @("7", "Ampere A100 / A30", "80-real", ""),
        @("8", "Ampere RTX 30 / A10 / A40", "86-real", ""),
        @("9", "Ada RTX 40 / L4 / L40", "89-real", ""),
        @("10", "Hopper H100 / H200", "90-real", ""),
        @("11", "Blackwell B100 / B200", "100-real", "CUDA 13"),
        @("12", "Blackwell B300 / GB300", "103-real", "CUDA 13"),
        @("13", "Jetson Thor", "110-real", "aarch64, build on the device"),
        @("14", "Blackwell RTX 50", "120-real", "CUDA 13"),
        @("15", "GB10 / DGX Spark", "121-real", "aarch64, build on the device")
    )
}

function Open-ArchList {
    $specs = Get-SpecsCached
    $b = Get-BuildCached
    $choices = @(Get-ArchChoices $specs)
    $script:ArchSel = 0
    for ($i = 0; $i -lt $choices.Count; $i++) {
        if ("$($choices[$i][2])" -eq "$($b.Arch)") { $script:ArchSel = $i }
    }
    $script:ArchPick = $true
}

function Close-ArchList { $script:ArchPick = $false }

# One place applies a lane, whether it came from a digit or from the picker.
function Set-BuildArchChoice($choice) {
    if (-not $choice -or -not "$($choice[2])") {
        Toast "this card reports no compute capability; press C and type an arch"
        return
    }
    $b = Get-BuildCached
    $b.Arch = "$($choice[2])"
    # A lane resolves the whole chain again, so a saved generator or toolkit
    # choice cannot leave a 1080 on the Visual Studio generator.
    $b.Cuda = "auto"
    $b.Generator = "auto"
    $b.Sm60 = "auto"
    Save-BuildConfig $b
    $plan = Get-BuildPlan (Get-SpecsCached) $b
    if ($plan.Blockers.Count -gt 0) { Toast $plan.Blockers[0] } else { Toast (Format-PlanShort $plan) }
}

function Screen-ArchList($lay) {
    $specs = Get-SpecsCached
    $b = Get-BuildCached
    $choices = @(Get-ArchChoices $specs)
    $n = $choices.Count
    if ($script:ArchSel -ge $n) { $script:ArchSel = $n - 1 }
    if ($script:ArchSel -lt 0) { $script:ArchSel = 0 }
    $body = New-Object System.Collections.ArrayList
    [void]$body.Add((Pad ((C $script:Accent "*") + (Mute " builds for this card now: ") +
        (C $script:Text "$($b.Arch)") + (Mute "   ") + (KC "enter") + (Mute " select"))))
    [void]$body.Add("")
    $room = [Math]::Max(1, $lay.Body - 4)
    $first = Win-Start $script:ArchSel $room $n
    $last = [Math]::Min($n, $first + $room)
    for ($i = $first; $i -lt $last; $i++) {
        $c = $choices[$i]
        $cur = "  "
        if ("$($c[2])" -eq "$($b.Arch)") { $cur = "* " }
        $plain = "  " + $cur + (PadT "$($c[0])" 2) + " " + (PadT "$($c[1])" 28) +
                 (PadT "$($c[2])" 11) + " " + "$($c[3])"
        $plain = Trunc-End $plain ([Math]::Max(20, $lay.Inner - 2))
        if ($i -eq $script:ArchSel) {
            [void]$body.Add((Row-Sel $plain $lay.Inner))
        } else {
            [void]$body.Add((Pad (C $script:Text $plain.TrimEnd())))
        }
    }
    if ($n -gt $room) { [void]$body.Add((Pad (Mute (Win-Label $first $room $n)))) }
    while ($body.Count -lt ($lay.Body - 1)) { [void]$body.Add("") }
    $c = $choices[$script:ArchSel]
    $note = "$($c[1])  $($c[2])"
    if ("$($c[3])") { $note += "  $($c[3])" }
    [void]$body.Add((Pad (C $script:Dim (Trunc-End (One-Line $note) ($lay.Inner - $script:Gutter)))))
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    return @{ Body = @($body); Hint = (Get-ScreenHints "ArchList" $lay.Inner); Title = "GPU architecture" }
}

function Handle-ArchListKey($k) {
    $kn = $k.Key.ToString()
    $kc = Get-KeyChar $k
    $choices = @(Get-ArchChoices (Get-SpecsCached))
    $n = $choices.Count
    if ($script:ArchSel -ge $n) { $script:ArchSel = $n - 1 }
    if ($script:ArchSel -lt 0) { $script:ArchSel = 0 }
    if ($kn -eq "Escape" -or $kn -eq "Backspace") { Close-ArchList; return $true }
    $page = [Math]::Max(1, $script:Lay.Body - 5)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:ArchSel -gt 0) { $script:ArchSel-- }; return $true }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:ArchSel -lt $n - 1) { $script:ArchSel++ }; return $true }
    if ($kn -eq "PageUp") { $script:ArchSel = [Math]::Max(0, $script:ArchSel - $page); return $true }
    if ($kn -eq "PageDown") { $script:ArchSel = [Math]::Min($n - 1, $script:ArchSel + $page); return $true }
    if ($kn -eq "Home") { $script:ArchSel = 0; return $true }
    if ($kn -eq "End") { $script:ArchSel = $n - 1; return $true }
    if ($kn -eq "Enter") {
        $pick = $choices[$script:ArchSel]
        $script:ArchPick = $false
        Set-BuildArchChoice $pick
        $script:Tab = "Build"
        $script:Mode = "tab"
        return $true
    }
    if ($kc -match '^[1-9]$') { $i = [int]$kc - 1; if ($i -lt $n) { $script:ArchSel = $i }; return $true }
    return $false
}

# An arch that no installed toolkit lists is still shown, with the reason, so a
# preset never looks like it will build when it cannot. The toolkit set does not
# change while the lab runs, so one answer per arch string lasts the session.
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
        "$($b.Dir)", "$($b.Vision)", "$($b.Extra)",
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
    [void]$body.Add((Field "CUDA arch" ((C $script:Text $b.Arch) + (Mute "   C changes it"))))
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
    if ($plan.NeedsSm60 -or "$($b.Sm60)" -ne "auto") {
        $smVal = "$($b.Sm60)"
        if ($smVal -eq "auto") { $smVal = "auto (on for this arch)" }
        [void]$body.Add((Field "sm60" ((C $script:Text $smVal) + (Mute "   M changes it"))))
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
    [void]$body.Add((Section "GPU ARCHITECTURE"))
    [void]$body.Add((Pad (Mute "1 is this card. 1-9 pick, p opens the full list with W/S and Enter.")))
    $choices = @(Get-ArchChoices $specs)
    $badPresets = @()
    foreach ($p in $choices) {
        $prob = Get-PresetProblem $p[2]
        if ($prob -and $p[2]) { $badPresets += ("arch " + $p[2] + " (" + $p[1] + "): " + $prob) }
    }
    # Two columns from 80 cells up (a standard and a full-screen window), one
    # column in a tight window. The label column follows the space, so a name is
    # never cut on a normal width.
    $half = [int][Math]::Ceiling($choices.Count / 2)
    $colW = [int][Math]::Floor($lay.Inner / 2)
    $labW = [Math]::Max(12, $colW - 17)
    if ($lay.Medium) {
        for ($r = 0; $r -lt $half; $r++) {
            $line = ""
            foreach ($p in @($choices[$r], $(if ($r + $half -lt $choices.Count) { $choices[$r + $half] } else { $null }))) {
                if (-not $p) { continue }
                $mark = "  "
                if ($b.Arch -eq $p[2]) { $mark = (C $script:Ok "* ") }
                $line += $mark + (C $script:Text (PadT "$($p[0])" 3)) + (C $script:Text (PadT $p[1] $labW)) +
                         (Mute (PadT $p[2] 10)) + "  "
            }
            [void]$body.Add((Pad $line.TrimEnd()))
        }
    } else {
        foreach ($p in $choices) {
            $mark = "  "
            if ($b.Arch -eq $p[2]) { $mark = (C $script:Ok "* ") }
            [void]$body.Add((Pad ($mark + (C $script:Text (PadT "$($p[0])" 3)) + (C $script:Text (PadT $p[1] 26)) + (Mute $p[2]))))
        }
    }
    foreach ($x in $badPresets) { Add-BuildCmd $body "note" $x $lay.Inner }

    [void]$body.Add("")
    [void]$body.Add((Section "EXACT COMMANDS"))
    $confText = (Join-Args $plan.Configure).Replace($Root, ".")
    $buildText = (Join-Args $plan.Build).Replace($Root, ".")
    $exeText = $plan.Exe.Replace($Root, ".")
    Add-BuildCmd $body "configure" $confText $lay.Inner
    Add-BuildCmd $body "build" $buildText $lay.Inner
    Add-BuildCmd $body "exe" $exeText $lay.Inner
    [void]$body.Add((Pad (Mute "GGML_NATIVE=ON, always a native build. The full output streams on the task screen.")))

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
# call resolves at run time. Only U is wired here; the engine page's restore
# digits 1-9 would collide with this page's presets.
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
    if ($kc -eq "M") {
        $needs = $false
        foreach ($x in @(Get-ArchBases "$($b.Arch)")) { if ($x -lt 75) { $needs = $true } }
        if (-not $needs -and "$($b.Sm60)" -eq "auto") {
            Toast "the Pascal/Volta code only matters below compute 7.5"
            return $true
        }
        $cycle = @("auto", "on", "off")
        $cur = "$($b.Sm60)"
        $i = [Array]::IndexOf($cycle, $cur)
        $b.Sm60 = "$($cycle[($i + 1) % $cycle.Count])"
        Save-BuildConfig $b
        Toast ("Pascal/Volta code " + $b.Sm60)
        return $true
    }
    if ($kc -eq "P") { Open-ArchList; return $true }
    if ($kc -match '^[1-9]$') {
        $choices = @(Get-ArchChoices $specs)
        $i = [int]$kc - 1
        if ($i -lt $choices.Count) { Set-BuildArchChoice $choices[$i] }
        return $true
    }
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
                         Cuda = "auto"; Generator = "auto"; Sm60 = "auto"; Extra = $b.Extra }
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
