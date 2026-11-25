# HyperStrata lab - Build tab.

function Screen-Build($lay) {
    $specs = Get-SpecsCached
    $b = Get-BuildCached
    $blockers = @(Get-BuildBlockers $specs)
    $body = New-Object System.Collections.ArrayList
    [void]$body.Add("")
    [void]$body.Add("  " + (C $script:Muted "GPU  ") + (C $script:Text $specs.GPU) + (Mute ("   compute " + $specs.CC)))
    [void]$body.Add("  " + (C $script:Muted "CPU  ") + (C $script:Text $specs.CPU) + (Mute ("   " + $specs.Cores + " cores / " + $specs.Threads + " threads   " + $specs.RAM + " GB")))
    if ($blockers.Count -gt 0) {
        [void]$body.Add("")
        foreach ($x in $blockers) { [void]$body.Add("  " + (C $script:Bad ("[STOP] " + $x))) }
    } else {
        [void]$body.Add("  " + (C $script:Ok "toolchain and NVIDIA card look ready"))
    }
    [void]$body.Add("")
    [void]$body.Add("  " + (CB $script:Accent "PRESETS"))
    $presets = @(
        @("1", "RTX 20 (Turing)", "arch 75"),
        @("2", "RTX 30 (Ampere)", "arch 86"),
        @("3", "RTX 40 (Ada)", "arch 89"),
        @("4", "RTX 50 (Blackwell)", "arch 120"),
        @("5", "several cards", "arch 75;86;89;120"),
        @("6", "this PC's card", ("arch " + $specs.Arch))
    )
    foreach ($p in $presets) {
        $mark = "  "
        if ($b.Arch -eq ($p[2] -replace 'arch ', '')) { $mark = (C $script:Ok " *") }
        [void]$body.Add("   " + (KC $p[0]) + $mark + "  " + (C $script:Text $p[1].PadRight(20)) + (Mute $p[2]))
    }
    [void]$body.Add("")
    [void]$body.Add("  " + (CB $script:Accent "SETTINGS"))
    [void]$body.Add("     " + (C $script:Text "arch      ") + (C $script:Warn $b.Arch) + (Mute "   A change"))
    [void]$body.Add("     " + (C $script:Text "jobs      ") + (C $script:Warn $b.Jobs) + (Mute "   J change"))
    [void]$body.Add("     " + (C $script:Text "dir       ") + (C $script:Warn $b.Dir) + (Mute "   D change"))
    $vision = "off"
    if ($b.Vision -eq "1") { $vision = "on" }
    [void]$body.Add("     " + (C $script:Text "pictures  ") + (C $script:Warn $vision) + (Mute "   V toggle"))
    [void]$body.Add("")
    $ba = Get-BuildArgs $b
    $confText = ("cmake " + ($ba.Configure -join " ")).Replace($Root, ".")
    $buildText = ("cmake " + ($ba.Build -join " ")).Replace($Root, ".")
    [void]$body.Add("  " + (C $script:Muted "configure  ") + (C $script:Dim $confText))
    [void]$body.Add("  " + (C $script:Muted "build      ") + (C $script:Dim $buildText))
    [void]$body.Add("")
    [void]$body.Add("  " + (Mute "Native build: GGML_NATIVE=ON, STRATA_PORTABLE=OFF."))
    while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
    $hint = (Hints @(@("b", "build"), @("x", "clean folder"), @("1-6", "preset"), @("a/j/d", "edit"), @("v", "pictures"), @("esc", "back")))
    return @{ Body = @($body); Hint = $hint; Title = "Build" }
}

function Handle-BuildKey($k) {
    $kc = Get-KeyChar $k
    $b = Get-BuildCached
    $specs = Get-SpecsCached
    if ($kc -eq "B") { Request-Build; return $true }
    if ($kc -eq "X") { Request-Clean; return $true }
    if ($kc -eq "V") {
        if ($b.Vision -eq "1") { $b.Vision = "0" } else { $b.Vision = "1" }
        Save-BuildConfig $b
        return $true
    }
    if ($kc -eq "A") { $script:Input = @{ Prompt = "CUDA arch"; Value = $b.Arch; Kind = "build"; Key = "Arch"; Model = $null }; return $true }
    if ($kc -eq "J") { $script:Input = @{ Prompt = "parallel jobs"; Value = $b.Jobs; Kind = "build"; Key = "Jobs"; Model = $null }; return $true }
    if ($kc -eq "D") { $script:Input = @{ Prompt = "build folder"; Value = $b.Dir; Kind = "build"; Key = "Dir"; Model = $null }; return $true }
    if ($kc -match '^[1-6]$') {
        switch ($kc) {
            "1" { $b.Arch = "75" }
            "2" { $b.Arch = "86" }
            "3" { $b.Arch = "89" }
            "4" { $b.Arch = "120" }
            "5" { $b.Arch = "75;86;89;120" }
            "6" { $b.Arch = $specs.Arch }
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
