# HyperStrata lab - first launch, in order.
#
# Step 0: what the lab does, one screen.
# Step 1: the engine for this PC. The hardware, the CUDA arch, the job count
#         and the picture encoder are all on this page; Enter builds.
# When the build succeeds the model folder prompt opens by itself, and only
# files whose architecture this engine runs become launchers.

function Start-Onboard {
    $script:Onboard = @{ Step = "welcome" }
    $script:Mode = "onboard"
    $script:Focus = "body"
}

function Complete-Onboard {
    $script:Onboard = $null
    $script:Mode = "tab"
}

function Start-OnboardBuild {
    # The page shows the current choice; C and J may have changed it. Build
    # exactly what the page says.
    Start-CmakeTask $Root "Building the engine"
}

function Screen-Onboard($lay) {
    $body = New-Object System.Collections.ArrayList
    $step = "welcome"
    if ($script:Onboard) { $step = "$($script:Onboard.Step)" }
    $engineThere = Test-Path $script:Engine

    if ($step -eq "welcome") {
        [void]$body.Add((Section "WELCOME"))
        [void]$body.Add((Pad (C $script:Text "This window builds the engine, finds your model files and starts one.")))
        [void]$body.Add("")
        [void]$body.Add((Pad ((C $script:Accent "1") + (C $script:Text "  Build the engine for this PC.") + (Mute "   tuned for this card, nothing else"))))
        [void]$body.Add((Pad ((C $script:Accent "2") + (C $script:Text "  Point at the folder that holds your model files.") + (Mute "   .gguf files"))))
        [void]$body.Add((Pad ((C $script:Accent "3") + (C $script:Text "  Start a model.") + (Mute "   Enter on Launchers"))))
        [void]$body.Add("")
        [void]$body.Add((Pad (Mute "You need an NVIDIA card, the CUDA Toolkit and CMake.")))
        [void]$body.Add((Pad (Mute "Also the Visual Studio C++ tools and Python 3.10 or newer.")))
        [void]$body.Add((Pad (Mute "The next page stops and names the ones that are missing. You type no commands.")))
        [void]$body.Add("")
        [void]$body.Add((Pad (Mute "The lab adds only files whose architecture this engine can run. Nothing else is listed.")))
        [void]$body.Add((Pad (Mute "Every step can be redone later: Build for the engine, Models for the folders, Settings for the engine file.")))
        if ($engineThere) {
            [void]$body.Add("")
            [void]$body.Add((Pad ((C $script:Ok "The engine is already built.") + (Mute "   Enter skips to the model folder."))))
        }
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        $hint = (Get-ScreenHints "Onboard" $lay.Inner)
        return @{ Body = @($body); Hint = $hint; Title = "First start" }
    }

    # Step 1: the engine and its exposed parameters.
    $specs = Get-SpecsCached
    $b = Get-BuildCached
    $tuned = Get-TunedBuild $specs
    $blockers = @(Get-BuildBlockers $specs)
    [void]$body.Add((Section "STEP 1  BUILD THE ENGINE"))
    [void]$body.Add((Field "GPU" ((C $script:Text $specs.GPU) + (Mute ("   compute " + $specs.CC)))))
    [void]$body.Add((Field "CPU" ((C $script:Text ("$($specs.Cores) cores / $($specs.Threads) threads")) + (Mute ("   " + $specs.RAM + " GB RAM")))))
    [void]$body.Add("")
    [void]$body.Add((Field "CUDA arch" ((C $script:Text $b.Arch) + (Mute "   C changes it"))))
    [void]$body.Add((Field "jobs" ((C $script:Text $b.Jobs) + (Mute "   J changes it"))))
    $pic = "off"
    if ($b.Vision -eq "1") { $pic = "on" }
    [void]$body.Add((Field "pictures" ((C $script:Text $pic) + (Mute "   V toggles the picture encoder"))))
    [void]$body.Add((Field "tuned" ((C $script:Ok ($tuned.Arch + ", " + $tuned.Jobs + " jobs")) + (Mute "   one-key choice for this PC"))))
    [void]$body.Add("")
    if ($blockers.Count -gt 0) {
        foreach ($x in $blockers) { [void]$body.Add((Pad (C $script:Bad ("STOP  " + $x)))) }
        [void]$body.Add((Pad (Mute "Fix the item above, then press Enter again.")))
    } elseif ($engineThere) {
        [void]$body.Add((Pad ((C $script:Ok "Engine ready.") + (Mute "   Enter goes to the model folder. B builds again."))))
    } else {
        [void]$body.Add((Pad (C $script:Text "Enter builds now." )))
        [void]$body.Add((Pad (Mute "The first build fetches about 36 MB of llama.cpp once, then compiles CUDA for this card only.")))
    }
    $last = $script:Task
    if ($last -and $last.Done -and -not $last.Ok -and "$($last.Title)" -match '(?i)build') {
        [void]$body.Add("")
        [void]$body.Add((Pad (C $script:Bad "The last build stopped.")))
        [void]$body.Add((Pad (C $script:Text (Get-BuildFailHint $last))))
    }
    [void]$body.Add("")
    [void]$body.Add((Pad ((Mute "The same parameters stay editable later on the ") + (KC "Build") + (Mute " page."))))
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Get-ScreenHints "Onboard" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "First start" }
}

function Handle-OnboardKey($k) {
    if (-not $script:Onboard) { $script:Mode = "tab"; return }
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $step = "$($script:Onboard.Step)"
    if ($kn -eq "Escape" -or $kn -eq "Backspace") {
        Complete-Onboard
        if (-not (Test-Path $script:Engine)) { $script:Tab = "Build" }
        else { $script:Tab = "Launchers" }
        Toast "you can start the steps again from Build and Models"
        return
    }
    if ($kn -eq "Delete") { Toast "this screen has nothing to remove"; return }
    if ($step -eq "welcome") {
        if ($kn -eq "Enter" -or $kn -eq "Spacebar") {
            if (Test-Path $script:Engine) { Start-Setup; return }
            $script:Onboard.Step = "engine"
        }
        return
    }
    # Engine step.
    if ($kc -eq "C") {
        $b = Get-BuildCached
        $script:Edit = @{ Prompt = "CUDA arch"; Value = "$($b.Arch)"; Kind = "build"; Key = "Arch"; Model = $null }
        return
    }
    if ($kc -eq "J") {
        $b = Get-BuildCached
        $script:Edit = @{ Prompt = "parallel jobs"; Value = "$($b.Jobs)"; Kind = "build"; Key = "Jobs"; Model = $null }
        return
    }
    if ($kc -eq "V") {
        $b = Get-BuildCached
        if ($b.Vision -eq "1") { $b.Vision = "0" } else { $b.Vision = "1" }
        Save-BuildConfig $b
        return
    }
    if ($kc -eq "B") { Start-OnboardBuild; return }
    if ($kn -eq "Enter" -or $kn -eq "Spacebar") {
        if (Test-Path $script:Engine) { Start-Setup; return }
        $blockers = @(Get-BuildBlockers (Get-SpecsCached))
        if ($blockers.Count -gt 0) { Toast $blockers[0]; return }
        Start-OnboardBuild
        return
    }
}
