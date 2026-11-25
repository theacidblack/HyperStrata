# HyperStrata lab - Build tab.

function Screen-Build($lay) {
    $specs = Get-SpecsCached
    $b = Get-BuildCached
    $blockers = @(Get-BuildBlockers $specs)
    $ba = Get-BuildArgs $b
    $eg = Get-CmakeGenerator $ba.Dir
    $body = New-Object System.Collections.ArrayList
    [void]$body.Add("")
    [void]$body.Add("  " + (C $script:Muted "GPU  ") + (C $script:Text $specs.GPU) + (Mute ("   compute " + $specs.CC)))
    [void]$body.Add("  " + (C $script:Muted "CPU  ") + (C $script:Text $specs.CPU) + (Mute ("   " + $specs.Cores + " cores / " + $specs.Threads + " threads   " + $specs.RAM + " GB")))
    if ($blockers.Count -gt 0) {
        foreach ($x in $blockers) { [void]$body.Add("  " + (C $script:Bad ("[STOP] " + $x))) }
    } else {
        [void]$body.Add("  " + (C $script:Ok "toolchain and NVIDIA card look ready"))
    }
    [void]$body.Add("")
    [void]$body.Add("  " + (CB $script:Text "THIS BUILD"))
    $cache = Join-Path $ba.Dir "CMakeCache.txt"
    $cfg = "new folder"
    if (Test-Path $cache) { $cfg = "configured" }
    [void]$body.Add("     " + (C $script:Text "engine    ") + (C $script:Warn $b.Dir) + (Mute ("   " + $eg.Generator + " / " + $eg.Platform + "   " + $cfg)))
    $vision = "off"
    if ($b.Vision -eq "1") { $vision = "on" }
    if ($b.Vision -eq "1") {
        $vdirName = "build-vision"
        $vg = Get-CmakeGenerator (Join-Path $Root $vdirName)
        $vsrc = Get-VisionSource
        $srcTxt = "fetches with the build"
        $srcCol = $script:Muted
        if ($vsrc) { $srcTxt = "source ready"; $srcCol = $script:Ok }
        elseif (Test-Path (Join-Path (Join-Path $Root $vdirName) "CMakeCache.txt")) { $srcTxt = "source missing"; $srcCol = $script:Bad }
        [void]$body.Add("     " + (C $script:Text "pictures  ") + (C $script:Warn $vdirName) + (Mute ("   " + $vg.Generator + "   ")) + (C $script:Ok $vision) + (Mute "   ") + (C $srcCol $srcTxt))
    } else {
        [void]$body.Add("     " + (C $script:Text "pictures  ") + (C $script:Muted $vision) + (Mute "   V turns it on"))
    }
    if (Test-Path $script:Engine) {
        $e = Get-Item $script:Engine
        [void]$body.Add("     " + (C $script:Text "engine exe") + (Mute ("   " + [math]::Round($e.Length / 1MB, 1) + " MB   built " + $e.LastWriteTime.ToString("dd MMM HH:mm"))))
    } else {
        [void]$body.Add("     " + (C $script:Text "engine exe") + (C $script:Bad "   not installed"))
    }
    $blogs = @(Get-LogFiles | Where-Object { $_.Name -like "build-*.log" })
    if ($blogs.Count -gt 0) {
        [void]$body.Add("     " + (C $script:Text "last log  ") + (Mute $blogs[0].Name) + (Mute ("   " + $blogs[0].LastWriteTime.ToString("dd MMM HH:mm"))))
    } else {
        [void]$body.Add("     " + (C $script:Text "last log  ") + (Mute "none yet"))
    }
    $tuned = Get-TunedBuild $specs
    [void]$body.Add("  " + (CB $script:Text "TUNED FOR THIS PC"))
    [void]$body.Add("     " + (Mute "arch    ") + (C $script:Ok $tuned.Arch) + (Mute "   " + $specs.GPU))
    [void]$body.Add("     " + (Mute "jobs    ") + (C $script:Ok $tuned.Jobs) + (Mute ("   " + $specs.Cores + " cores, native CPU")))
    [void]$body.Add("     " + (C $script:Text "O builds it") + (Mute "   C, J, F, V change it by hand"))
    [void]$body.Add("")
    [void]$body.Add("  " + (KC "B") + (C $script:Text " incremental build   ") + (KC "N") + (C $script:Text " new engine (clean folder)") + (Mute "   pictures may warn, the engine installs"))
    if (-not (Test-Path (Join-Path (Join-Path $Root $b.Dir) "CMakeCache.txt"))) {
        [void]$body.Add("  " + (Mute "First build: fetches 36 MB of llama.cpp source once, then compiles CUDA. It can wait here for minutes."))
    }
    [void]$body.Add("")
    $confText = ("cmake " + ($ba.Configure -join " ")).Replace($Root, ".")
    $buildText = ("cmake " + ($ba.Build -join " ")).Replace($Root, ".")
    [void]$body.Add("  " + (C $script:Muted "configure  ") + (C $script:Log $confText))
    [void]$body.Add("  " + (C $script:Muted "build      ") + (C $script:Log $buildText))
    [void]$body.Add("")
    [void]$body.Add("  " + (CB $script:Text "PRESETS"))
    $presets = @(
        @("1", "RTX 20 (Turing)", "arch 75-real"),
        @("2", "RTX 30 (Ampere)", "arch 86-real"),
        @("3", "RTX 40 (Ada)", "arch 89-real"),
        @("4", "RTX 50 (Blackwell)", "arch 120-real"),
        @("5", "several cards", "arch 75;86;89;120"),
        @("6", "this PC's card", ("arch " + $specs.ArchReal))
    )
    foreach ($p in $presets) {
        $mark = "  "
        if ($b.Arch -eq ($p[2] -replace 'arch ', '')) { $mark = (C $script:Ok " *") }
        [void]$body.Add("   " + (KC $p[0]) + $mark + "  " + (C $script:Text $p[1].PadRight(20)) + (Mute $p[2]))
    }
    [void]$body.Add("")
    [void]$body.Add("  " + (CB $script:Text "SETTINGS"))
    [void]$body.Add("     " + (C $script:Text "arch      ") + (C $script:Warn $b.Arch) + (Mute "   C change"))
    [void]$body.Add("     " + (C $script:Text "jobs      ") + (C $script:Warn $b.Jobs) + (Mute "   J change"))
    [void]$body.Add("     " + (C $script:Text "dir       ") + (C $script:Warn $b.Dir) + (Mute "   F change"))
    [void]$body.Add("     " + (C $script:Text "pictures  ") + (C $script:Warn $vision) + (Mute "   V toggle"))
    [void]$body.Add("")
    [void]$body.Add("  " + (Mute "Native build: GGML_NATIVE=ON, STRATA_PORTABLE=OFF."))

    $lines = @($body)
    $maxOff = [Math]::Max(0, $lines.Count - $lay.Body)
    if ($script:BuildOff -gt $maxOff) { $script:BuildOff = $maxOff }
    if ($script:BuildOff -lt 0) { $script:BuildOff = 0 }
    if ($script:BuildOff -gt 0) { $lines = @($lines[$script:BuildOff..($lines.Count - 1)]) }
    if ($lines.Count -gt $lay.Body) { $lines = @($lines[0..($lay.Body - 1)]) }
    $body = New-Object System.Collections.ArrayList
    foreach ($l in $lines) { [void]$body.Add($l) }
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Hints @(@("b", "build"), @("o", "tuned"), @("n", "new engine"), @("w/s", "scroll"), @("x", "clean"), @("1-6", "preset"), @("c/j/f", "edit"), @("v", "pictures"), @("esc", "back")))
    return @{ Body = @($body); Hint = $hint; Title = "Build" }
}

function Handle-BuildKey($k) {
    $kc = Get-KeyChar $k
    $b = Get-BuildCached
    $specs = Get-SpecsCached
    $kn = $k.Key.ToString()
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:BuildOff -gt 0) { $script:BuildOff--; return $true }; return $false }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { $script:BuildOff++; return $true }
    if ($kn -eq "PageUp") { $script:BuildOff = [Math]::Max(0, $script:BuildOff - 8); return $true }
    if ($kn -eq "PageDown") { $script:BuildOff += 8; return $true }
    if ($kn -eq "Home") { $script:BuildOff = 0; return $true }
    if ($kc -eq "B") { $script:Confirm = @{ Text = "build the engine now? this compiles CUDA for several minutes"; Kind = "build-plain" }; return $true }
    if ($kc -eq "O") { Request-TunedBuild; return $true }
    if ($kc -eq "X") { Request-Clean; return $true }
    if ($kc -eq "N") { Request-NewBuild; return $true }
    if ($kc -eq "V") {
        if ($b.Vision -eq "1") { $b.Vision = "0" } else { $b.Vision = "1" }
        Save-BuildConfig $b
        return $true
    }
    if ($kc -eq "C") { $script:Edit = @{ Prompt = "CUDA arch"; Value = $b.Arch; Kind = "build"; Key = "Arch"; Model = $null }; return $true }
    if ($kc -eq "J") { $script:Edit = @{ Prompt = "parallel jobs"; Value = $b.Jobs; Kind = "build"; Key = "Jobs"; Model = $null }; return $true }
    if ($kc -eq "F") { $script:Edit = @{ Prompt = "build folder"; Value = $b.Dir; Kind = "build"; Key = "Dir"; Model = $null }; return $true }
    if ($kc -match '^[1-6]$') {
        switch ($kc) {
            "1" { $b.Arch = "75-real" }
            "2" { $b.Arch = "86-real" }
            "3" { $b.Arch = "89-real" }
            "4" { $b.Arch = "120-real" }
            "5" { $b.Arch = "75;86;89;120" }
            "6" { $b.Arch = $specs.ArchReal }
        }
        Save-BuildConfig $b
        Toast ("arch " + $b.Arch)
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
    $bb = $b
    $tt = $t
    $act = {
        $bb.Arch = $tt.Arch
        $bb.Jobs = $tt.Jobs
        Save-BuildConfig $bb
        Toast ("tuned build: arch " + $bb.Arch + ", " + $bb.Jobs + " jobs")
        Start-CmakeTask $Root "Building a tuned engine"
    }.GetNewClosure()
    $have = Test-Path $script:Engine
    $ask = "build an engine tuned for this PC now? the first build fetches 36 MB once and compiles CUDA; it is the slow step"
    if ($have) { $ask = "build a new engine tuned for this PC now? it is the slow step" }
    $script:Confirm = @{ Text = $ask; Yes = $act }
}

function Request-NewBuild {
    $b = Get-BuildCached
    $ba = Get-BuildArgs $b
    $dir = $ba.Dir
    $act = {
        if (Test-Path $dir) { Remove-Item $dir -Recurse -Force }
        Start-CmakeTask $Root "Building a new engine"
    }.GetNewClosure()
    $script:Confirm = @{ Text = ("build a new engine in " + $dir + "? the folder is deleted first; this is a full rebuild"); Yes = $act }
}

function Request-Clean {
    $b = Get-BuildCached
    $ba = Get-BuildArgs $b
    if (-not (Test-Path $ba.Dir)) { Toast "nothing to clean: the folder does not exist"; return }
    if (-not (Test-Path (Join-Path $ba.Dir "CMakeCache.txt"))) { Toast "that folder is not a cmake build folder"; return }
    $mb = [math]::Round((Get-ChildItem $ba.Dir -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum / 1MB, 0)
    $dir = $ba.Dir
    $act = { Remove-Item $dir -Recurse -Force; Toast "build folder removed" }.GetNewClosure()
    $script:Confirm = @{ Text = ("delete " + $ba.Dir + " (" + $mb + " MB)?"); Yes = $act }
}
