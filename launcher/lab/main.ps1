# HyperStrata lab - startup state, event loop and tests.

function Load-All {
    $script:Cat = Get-Catalog
    $script:ReadyAt = [datetime]::MinValue
    $script:LogsAt = [datetime]::MinValue
    $script:UpdAt = [datetime]::MinValue
    $script:CatalogForBoot = $script:Cat
    $script:Lay = Get-Layout
}

function Show-App {
    $redirected = [Console]::IsInputRedirected
    if ($redirected -or -not $script:Ansi) {
        $lay = Get-Layout
        Paint $lay (Get-Screen $lay)
        return
    }
    $needSetup = $false
    $ready = 0
    foreach ($m in @($script:Cat.models)) { if ($m.gguf -and (Test-Path -LiteralPath $m.gguf)) { $ready++ } }
    if ($ready -eq 0) { $needSetup = $true }
    if (-not $script:FirstRun) { Start-Boot }
    # The engine is the prerequisite; launchers are the destination. Setup is a
    # step inside that, never the place an installed lab opens on.
    if (-not (Test-Path $script:Engine)) {
        $script:Tab = "Build"
        Request-TunedBuild
    } elseif ($script:FirstRun -and $needSetup) {
        Start-Setup
    } elseif ($needSetup) {
        # Engine built, nothing runnable yet: the Models tab is where a folder
        # becomes launchers.
        $script:Tab = "Models"
        $script:Focus = "body"
    } else {
        $script:Tab = "Launchers"
        $script:Focus = "body"
    }
    [Console]::Out.Write("$script:E[?25l")
    [Console]::Out.Flush()
    $lastPaint = [DateTime]::MinValue
    $lastLive = [DateTime]::MinValue
    while (-not $script:Quit) {
        $keyed = $false
        $busy = ($script:Mode -eq "task")
        if (-not $busy) { $busy = (Get-ServerInfoCached).Running }
        $wait = 30
        $deadline = (Get-Date).AddMilliseconds($wait)
        while ((Get-Date) -lt $deadline) {
            if ([Console]::KeyAvailable) {
                $k = [Console]::ReadKey($true)
                Handle-Key $k
                $keyed = $true
                break
            }
            Start-Sleep -Milliseconds 4
        }
        $now = Get-Date
        $tick = 250
        if (-not $busy) { $tick = 1000 }
        $need = $keyed -or (($now - $lastPaint).TotalMilliseconds -ge $tick)
        if ($need) {
            if ($busy -or $keyed) { Update-Live; Update-Task; Read-RunTap; Update-RunTail }
            elseif (($now - $lastLive).TotalMilliseconds -ge 1000) { Update-Live; Update-Task; Read-RunTap; Update-RunTail }
            $lastLive = Get-Date
            $lay = Get-Layout
            $script:Lay = $lay
            $view = Get-Screen $lay
            Paint $lay $view
            $lastPaint = Get-Date
        }
    }
    [Console]::Out.Write("$script:E[?25h$script:E[0m")
    [Console]::Out.Flush()
}

function Show-SelfTest {
    $s = Get-Specs
    Write-Host "GPU:  $($s.GPU)  cc $($s.CC)  arch $($s.Arch)"
    Write-Host "CPU:  $($s.CPU)  $($s.Cores)c/$($s.Threads)t  recommended threads $($s.RecThreads)"
    Write-Host "RAM:  $($s.RAM) GB"
    $cat = Get-Catalog
    $set = @($cat.models | Where-Object { -not [string]::IsNullOrWhiteSpace($_.gguf) -and (Test-Path $_.gguf) }).Count
    Write-Host "models: $($set)/$(@($cat.models).Count) configured"
    foreach ($m in $cat.models) { Write-Host ("  " + $m.id.PadRight(14) + " " + $m.family.PadRight(9) + " " + $m.title) }
    Write-Host ("engine: " + (Test-Path $script:Engine))
}

function Screen-TooSmall($lay) {
    return @{ Body = @("Window too small: need 54 x 14, now " + $lay.W + " x " + $lay.H); Hint = ""; Title = "Lab" }
}

function Get-Screen($lay) {
    if ($lay.TooSmall) { return (Screen-TooSmall $lay) }
    $view = $null
    switch ($script:Mode) {
        "task"    { $view = Screen-Task $lay }
        "editor"  { $view = Screen-Editor $lay }
        "preset"  { $view = Screen-Preset $lay }
        "picker"  { $view = Screen-Picker $lay }
        "logview" { $view = Screen-LogView $lay }
        "setup"   { $view = Screen-Setup $lay }
        default {
            switch ($script:Tab) {
                "Models"       { $view = Screen-Models $lay }
                "Build"        { $view = Screen-Build $lay }
                "Server"       { $view = Screen-Server $lay }
                "Architecture" { $view = Screen-Arch $lay }
                "Heat Map"     { $view = Screen-Experts $lay }
                default   { $view = Screen-Dashboard $lay }
            }
        }
    }
    if (-not $view.Hint) { $view.Hint = "" }
    if ($script:Mode -eq "tab" -and $script:Focus -eq "tabs") {
        $view.Hint = (Hints @(@("a/d or left/right", "tab"), @("down", "open"), @("esc", "tabs"), @("q", "quit")))
    }
    if ($script:Confirm) {
        $view.Hint = " " + (C $script:Warn "?") + " " + (C $script:Text $script:Confirm.Text) + "  " + (C $script:Warn "[y/N]") + " "
    } elseif ($script:Edit) {
        $view.Hint = " " + (C $script:Accent ">") + " " + (C $script:Muted $script:Edit.Prompt) + (C $script:Text (": " + $script:Edit.Value)) + (C $script:Accent "_") + " "
    }
    return $view
}
