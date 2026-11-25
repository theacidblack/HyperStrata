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
    if (-not (Test-Path $script:Engine)) { $script:Tab = "Build"; Request-TunedBuild }
    elseif ($needSetup) { Start-Setup }
    [Console]::Out.Write("$script:E[?25l")
    [Console]::Out.Flush()
    while (-not $script:Quit) {
        Update-Live
        Update-Task
        Update-RunTail
        $lay = Get-Layout
        $script:Lay = $lay
        $view = Get-Screen $lay
        Paint $lay $view
        $budget = 83
        if ($script:Mode -eq "task" -or (Get-ServerInfoCached).Running) { $budget = 41 }
        $deadline = (Get-Date).AddMilliseconds($budget)
        while ((Get-Date) -lt $deadline) {
            if ([Console]::KeyAvailable) {
                $k = [Console]::ReadKey($true)
                Handle-Key $k
                break
            }
            Start-Sleep -Milliseconds 8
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
        "picker"  { $view = Screen-Picker $lay }
        "logview" { $view = Screen-LogView $lay }
        "setup"   { $view = Screen-Setup $lay }
        default {
            switch ($script:Tab) {
                "Models"  { $view = Screen-Models $lay }
                "Build"   { $view = Screen-Build $lay }
                "Experts" { $view = Screen-Experts $lay }
                "Logs"    { $view = Screen-Logs $lay }
                "Update"  { $view = Screen-Update $lay }
                default   { $view = Screen-Dashboard $lay }
            }
        }
    }
    if (-not $view.Hint) { $view.Hint = "" }
    if ($script:Mode -ne "task" -and (Toast-Fresh) -and @($view.Body).Count -gt 0) {
        $b = @($view.Body)
        $b[$b.Count - 1] = "  " + (C $script:Warn ("! " + $script:Toast.Text))
        $view.Body = $b
    }
    if ($script:Mode -eq "tab" -and $script:Focus -eq "tabs") {
        $view.Hint = (Hints @(@("a/d or left/right", "tab"), @("down", "open"), @("esc", "dashboard"), @("q", "quit")))
    }
    if ($script:Confirm) {
        $view.Hint = " " + (C $script:Warn "?") + " " + (C $script:Text $script:Confirm.Text) + "  " + (C $script:Warn "[y/N]") + " "
    } elseif ($script:Edit) {
        $view.Hint = " " + (C $script:Accent ">") + " " + (C $script:Muted $script:Edit.Prompt) + (C $script:Text (": " + $script:Edit.Value)) + (C $script:Accent "_") + " "
    }
    return $view
}
