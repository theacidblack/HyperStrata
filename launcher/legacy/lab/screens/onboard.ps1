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
        $specs = Get-SpecsCached
        $b = Get-BuildCached
        $tuned = Get-TunedBuild $specs
        $blockers = @(Get-BuildBlockers $specs $b)
        $tks = @(Get-CudaToolkits)
        [void]$body.Add((Section "WELCOME"))
        [void]$body.Add((Pad (C $script:Text "This window builds the engine, finds your model files and starts one.")))
        [void]$body.Add("")
        [void]$body.Add((Pad ((C $script:Accent "1") + (C $script:Text "  Build the engine for this PC.") + (Mute "   tuned for this card, nothing else"))))
        [void]$body.Add((Pad ((C $script:Accent "2") + (C $script:Text "  Point at the folder that holds your model files.") + (Mute "   .gguf files"))))
        [void]$body.Add((Pad ((C $script:Accent "3") + (C $script:Text "  Start a model.") + (Mute "   Enter on Launchers"))))
        [void]$body.Add("")
        # The card and the one next action, read from the same detection the
        # build page uses. Nothing here is guessed.
        [void]$body.Add((Section "THIS PC"))
        $room = (Field-Room $lay.Inner)
        $gpu = "$($specs.GPU)   compute $($specs.CC)"
        [void]$body.Add((Field "GPU" (C $script:Text (Trunc-End $gpu $room))))
        $cpu = "$($specs.Cores) cores / $($specs.Threads) threads   $($specs.RAM) GB RAM"
        [void]$body.Add((Field "CPU" (C $script:Text (Trunc-End $cpu $room))))
        if ($blockers.Count -gt 0) {
            # Name up to three, then the count. One line understated the work on
            # a PC that lacks several tools at once.
            $shown = [Math]::Min(3, $blockers.Count)
            for ($bi = 0; $bi -lt $shown; $bi++) {
                $label = ""
                if ($bi -eq 0) { $label = "tools" }
                [void]$body.Add((Field $label (C $script:Bad (Trunc-End "$($blockers[$bi])" $room))))
            }
            if ($blockers.Count -gt $shown) {
                [void]$body.Add((Field "" (C $script:Warn ("and " + ($blockers.Count - $shown) + " more; the next page lists every one"))))
            }
        } else {
            [void]$body.Add((Field "tools" (C $script:Ok "cmake, nvcc and the C++ tools look ready")))
        }
        if ($tks.Count -gt 0) {
            $tv = (@($tks | ForEach-Object { "$($_.Version)" }) -join ", ")
            [void]$body.Add((Field "CUDA" (C $script:Ok (Trunc-End ("CUDA " + $tv + " found") $room))))
        } else {
            [void]$body.Add((Field "CUDA" (C $script:Bad "no toolkit found; the next page names it")))
        }
        $build = "arch $($tuned.Arch), $($tuned.Jobs) jobs, tuned for this card"
        [void]$body.Add((Field "build" (C $script:Text (Trunc-End $build $room))))
        if (Test-LabVenv) { [void]$body.Add((Field "python" (C $script:Ok "private folder ready"))) }
        elseif (@(Get-SystemMissing).Count -eq 0) { [void]$body.Add((Field "python" (C $script:Ok "your Python has the packages"))) }
        elseif (Test-NeedsVenvStep) { [void]$body.Add((Field "python" (C $script:Warn "the next step adds the missing packages"))) }
        else { [void]$body.Add((Field "python" (C $script:Text "uses the Python on this PC"))) }
        if ($engineThere) { [void]$body.Add((Field "engine" (C $script:Ok "built"))) }
        else { [void]$body.Add((Field "engine" (C $script:Warn "not built yet"))) }
        $next = "Enter builds the engine for this PC"
        if ($engineThere) { $next = "Enter goes to the model folder" }
        elseif ($blockers.Count -gt 0) { $next = "Enter names the first missing tool" }
        [void]$body.Add((Field "next" (C $script:Accent $next)))
        [void]$body.Add("")
        [void]$body.Add((Pad (Mute "You need an NVIDIA card, the CUDA Toolkit and CMake.")))
        if (Test-LabWindows) {
            [void]$body.Add((Pad (Mute "Also the Visual Studio C++ tools and Python 3.11 or newer.")))
        } else {
            [void]$body.Add((Pad (Mute "Also Ninja and Python 3.11 or newer.")))
        }
        [void]$body.Add((Pad (Mute "The next page stops and names the ones that are missing. You type no commands.")))
        [void]$body.Add("")
        [void]$body.Add((Pad (Mute "The lab adds only files whose architecture this engine can run. Nothing else is listed.")))
        [void]$body.Add((Pad (Mute "Every step can be redone later: Build for the engine, Models for the folders, Settings for the engine file.")))
        [void]$body.Add((Pad (Mute "Model files are read by header only; nothing is loaded until you start one.")))
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        $hint = (Get-ScreenHints "Onboard" $lay.Inner)
        return @{ Body = @($body); Hint = $hint; Title = "First start" }
    }

    # Step 1: the private Python. It comes before the engine because the server,
    # the tokenizer tool and their packages are needed to run anything at all.
    if ($step -eq "python") {
        [void]$body.Add((Section "STEP 0  A PYTHON FOR THE LAB"))
        [void]$body.Add((Pad (C $script:Text "The server needs a few Python packages. The lab uses the Python on this PC and adds only what is missing.")))
        [void]$body.Add("")
        $room = (Field-Room $lay.Inner)
        [void]$body.Add((Field "folder" (C $script:Log (Trunc-Path (Get-VenvDir) $room))))
        $miss = @(Get-SystemMissing)
        [void]$body.Add((Field "missing" (C $script:Warn (Trunc-End (($miss -join ", ")) $room))))
        [void]$body.Add((Field "adds" (C $script:Ok "nothing to the Python already on this PC")))
        [void]$body.Add((Field "size" (C $script:Text "small: only the missing packages, one download")))
        $py = Get-SystemPython
        if ($py) { [void]$body.Add((Field "python found" (C $script:Text (Trunc-Path $py $room)))) }
        else { [void]$body.Add((Field "python found" (C $script:Bad "none; install Python 3.11+ with Add python.exe to PATH"))) }
        [void]$body.Add("")
        if ($py) {
            [void]$body.Add((Pad ((C $script:Accent "Enter installs the missing packages in that folder now."))))
        } else {
            [void]$body.Add((Pad ((C $script:Bad "Install Python first, then open the lab again."))))
        }
        [void]$body.Add((Pad ((Mute "It runs here, in this window. No console opens. Nothing restarts."))))
        [void]$body.Add("")
        [void]$body.Add((Pad (Mute "Esc skips it: the lab then uses your own Python, and the missing packages must be installed there.")))
        [void]$body.Add((Pad (Mute "To undo it later, delete the folder above. No file outside it is changed.")))
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
        $hint = (Get-ScreenHints "Onboard" $lay.Inner)
        $title = "First start"
        if ("$($script:Onboard.Only)" -eq "True") { $title = "Setup" }
        return @{ Body = @($body); Hint = $hint; Title = $title }
    }

    # Step 1: the engine and its exposed parameters.
    $specs = Get-SpecsCached
    $b = Get-BuildCached
    $tuned = Get-TunedBuild $specs
    $state = $null
    if (Get-Command Get-BuildPageState -ErrorAction SilentlyContinue) {
        $state = Get-BuildPageState $specs $b
    }
    $plan = $null
    if ($state) { $plan = $state.Plan; $blockers = @($state.Blockers) }
    else { $blockers = @(Get-BuildBlockers $specs $b) }
    [void]$body.Add((Section "STEP 1  BUILD THE ENGINE"))
    $cardRoom = (Field-Room $lay.Inner)
    [void]$body.Add((Field "GPU" (C $script:Text (Trunc-End ("$($specs.GPU)   compute $($specs.CC)") $cardRoom))))
    [void]$body.Add((Field "CPU" (C $script:Text (Trunc-End ("$($specs.Cores) cores / $($specs.Threads) threads   $($specs.RAM) GB RAM") $cardRoom))))
    [void]$body.Add("")
    [void]$body.Add((Field "CUDA arch" ((C $script:Text $b.Arch) + (Mute "   C changes it"))))
    [void]$body.Add((Field "jobs" ((C $script:Text $b.Jobs) + (Mute "   J changes it"))))
    $pic = "off"
    if ($b.Vision -eq "1") { $pic = "on" }
    [void]$body.Add((Field "pictures" ((C $script:Text $pic) + (Mute "   V toggles the picture encoder"))))
    [void]$body.Add((Field "tuned" ((C $script:Ok ($tuned.Arch + ", " + $tuned.Jobs + " jobs")) + (Mute "   one-key choice for this PC"))))
    # The action sits above the build details, so it is the first thing a short
    # window shows after the detected card.
    if ($blockers.Count -gt 0) {
        foreach ($x in $blockers) { [void]$body.Add((Pad (C $script:Bad ("STOP  " + $x)))) }
        [void]$body.Add((Pad (Mute "Fix the item above, then press Enter again.")))
    } elseif ($engineThere) {
        [void]$body.Add((Pad ((C $script:Ok "Engine ready.") + (Mute "   Enter goes to the model folder. B builds again."))))
    } else {
        [void]$body.Add((Pad ((C $script:Text "Enter builds now.") + (Mute "   tuned for this PC"))))
    }
    [void]$body.Add("")
    [void]$body.Add((Section "THE BUILD"))
    $room = (Field-Room $lay.Inner)
    $tkShow = "not found"
    if ($plan -and $plan.Toolkit) { $tkShow = "CUDA " + $plan.Toolkit.Version }
    [void]$body.Add((Field "toolkit" ((C $script:Text $tkShow) + (Mute "   K changes it"))))
    if ($plan -and $plan.Toolkit) {
        [void]$body.Add((Field "cuda path" (C $script:Log (Trunc-Path "$($plan.Toolkit.Path)" $room))))
    }
    $genShow = "$($b.Generator)"
    if ($plan) {
        if ("$($plan.Generator)" -eq "vs") { $genShow = "Visual Studio 17 2022" }
        else { $genShow = "Ninja" }
    }
    [void]$body.Add((Field "generator" ((C $script:Text $genShow) + (Mute "   G changes it"))))
    $dirShow = "$($b.Dir)"
    if ($plan) { $dirShow = "$($plan.DirName)" }
    [void]$body.Add((Field "folder" ((C $script:Text $dirShow) + (Mute "   F changes it"))))
    if ($engineThere) {
        $e = Get-Item $script:Engine
        [void]$body.Add((Field "installed" ((C $script:Ok $script:EngineRel) + (Mute ("   " + [math]::Round($e.Length / 1MB, 1) + " MB   built " + $e.LastWriteTime.ToString("dd MMM HH:mm"))))))
    } else {
        [void]$body.Add((Field "installed" (C $script:Bad "not built yet")))
    }
    $srcCache = Join-Path $LabHome "src/llama.cpp"
    $srcShow = "fetched once on the first build"
    if (Test-Path (Join-Path $srcCache "ggml/CMakeLists.txt")) { $srcShow = "local copy in src\llama.cpp" }
    [void]$body.Add((Field "source" (C $script:Text $srcShow)))
    if ($plan -and "$($plan.InstallNote)") {
        [void]$body.Add((Field "this build" (C $script:Text (Trunc-End (One-Line "$($plan.InstallNote)") $room))))
    }
    if ($plan) {
        $shown = 0
        foreach ($n in @($plan.Notes)) {
            if ($shown -ge 2) { break }
            [void]$body.Add((Pad (Mute (Trunc-End (One-Line "$n") ([Math]::Max(10, $lay.Inner - 4))))))
            $shown++
        }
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
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    $hint = (Get-ScreenHints "Onboard" $lay.Inner)
    return @{ Body = @($body); Hint = $hint; Title = "First start" }
}

function Handle-OnboardKey($k) {
    if (-not $script:Onboard) { $script:Mode = "tab"; return }
    $kc = Get-KeyChar $k
    $kn = $k.Key.ToString()
    $step = "$($script:Onboard.Step)"
    if ($step -eq "python") {
        # Skipping the private Python is a choice, not leaving the first start.
        if ($kn -eq "Escape" -or $kn -eq "Backspace") {
            Set-PythonDeclined
            if ("$($script:Onboard.Only)" -eq "True") { Complete-Onboard; Toast "keeping your own Python: Settings P makes the private folder later"; return }
            $script:Onboard.Step = "engine"
            Toast "keeping your own Python: install requirements.txt there if a package is missing"
            return
        }
        if ($kn -eq "Enter" -or $kn -eq "Spacebar") {
            Start-LabVenvTask
            return
        }
        return
    }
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
            if (Test-NeedsVenvStep) { $script:Onboard.Step = "python"; return }
            $script:Onboard.Step = "engine"
            return
        }
        # The hint bar offers the build keys on this step too, so they act here
        # by moving to the engine step, where their action lives.
        if ($kc -notin @("B", "C", "J", "V")) { return }
        $script:Onboard.Step = "engine"
    }
    # Engine step.
    $b = Get-BuildCached
    if ($kc -eq "C") {
        $script:Edit = @{ Prompt = "CUDA arch"; Value = "$($b.Arch)"; Kind = "build"; Key = "Arch"; Model = $null }
        return
    }
    if ($kc -eq "J") {
        $script:Edit = @{ Prompt = "parallel jobs"; Value = "$($b.Jobs)"; Kind = "build"; Key = "Jobs"; Model = $null }
        return
    }
    if ($kc -eq "V") {
        if ($b.Vision -eq "1") { $b.Vision = "0" } else { $b.Vision = "1" }
        Save-BuildConfig $b
        return
    }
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
        return
    }
    if ($kc -eq "G") {
        $cycle = @("auto", "vs", "ninja")
        $cur = "$($b.Generator)"
        $i = [Array]::IndexOf($cycle, $cur)
        $b.Generator = "$($cycle[($i + 1) % $cycle.Count])"
        Save-BuildConfig $b
        $plan = Get-BuildPlan (Get-SpecsCached) $b
        if ($plan.Blockers.Count -gt 0) { Toast $plan.Blockers[0] } else { Toast ("generator " + $plan.Generator) }
        return
    }
    if ($kc -eq "F") {
        $script:Edit = @{ Prompt = "build folder"; Value = "$($b.Dir)"; Kind = "build"; Key = "Dir"; Model = $null }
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
