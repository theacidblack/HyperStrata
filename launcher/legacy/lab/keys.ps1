# HyperStrata lab - one key registry for every screen.
#
# The law: W A S D, all four arrows, PageUp PageDown Home End, Tab Shift+Tab,
# Enter, Esc, Backspace, Del, ? and y/n in a confirm are reserved. A screen
# never binds a reserved key to an action. Tab is the only tab key and it is
# circular. A/D change the tab only on a tab page; a modal screen that does
# not consume them must not advertise them.
#
# Every hint line and the help screen come from this table, so one edit here
# changes one exact place.

# y and n are reserved only while a confirm is open, so a screen may still use
# them as ordinary letters at any other time.
$script:ReservedKeys = @(
    "W", "A", "S", "D", "UP", "DOWN", "LEFT", "RIGHT",
    "PAGEUP", "PAGEDOWN", "HOME", "END",
    "TAB", "SHIFT+TAB", "ENTER", "ESC", "BACKSPACE", "DEL", "?"
)

# Global keys. Scope "always" fires even while typing; "outside" does not.
$script:KeyGlobal = @(
    @{ Key = "w/up";      Action = "move-up";     Scope = "outside"; Hint = "w/s";          Label = "move" }
    @{ Key = "s/down";    Action = "move-down";   Scope = "outside"; Hint = "w/s";          Label = "" }
    @{ Key = "a/left";    Action = "prev-tab";    Scope = "outside"; Hint = "a/d";          Label = "tab" }
    @{ Key = "d/right";   Action = "next-tab";    Scope = "outside"; Hint = "a/d";          Label = "" }
    @{ Key = "pgup";      Action = "page-up";     Scope = "outside"; Hint = "pgup/pgdn";    Label = "page" }
    @{ Key = "pgdn";      Action = "page-down";   Scope = "outside"; Hint = "pgup/pgdn";    Label = "" }
    @{ Key = "home";      Action = "home";        Scope = "outside"; Hint = "home/end";     Label = "ends" }
    @{ Key = "end";       Action = "end";         Scope = "outside"; Hint = "home/end";     Label = "" }
    @{ Key = "tab";       Action = "next-tab";    Scope = "outside"; Hint = "tab";          Label = "tabs" }
    @{ Key = "shift+tab"; Action = "prev-tab";    Scope = "outside"; Hint = "";             Label = "" }
    @{ Key = "enter";     Action = "activate";    Scope = "outside"; Hint = "enter";        Label = "open" }
    @{ Key = "esc";       Action = "back";        Scope = "always";  Hint = "esc";          Label = "back" }
    @{ Key = "backspace"; Action = "back";        Scope = "outside"; Hint = "";             Label = "" }
    @{ Key = "del";       Action = "remove";      Scope = "outside"; Hint = "del";          Label = "remove (asks)" }
    @{ Key = "?";         Action = "help";        Scope = "always";  Hint = "?";            Label = "keys" }
    @{ Key = "y";         Action = "confirm-yes"; Scope = "confirm"; Hint = "";             Label = "" }
    @{ Key = "n";         Action = "confirm-no";  Scope = "confirm"; Hint = "";             Label = "" }
)

# One section per screen. Fields:
#   Handler    the key handler function, checked to exist
#   List       the screen has a movable list; adds w/s and page/home hints
#   Horizontal it has a left/right axis; adds the a/d hint
#   Nav        the word after w/s in the hint
#   HNav       the word after a/d in the hint
#   EnterHint  the word after enter in the hint
#   EscHint    the word after esc in the hint (empty means no esc hint)
#   Keys       action rows: Key, Action, HintKey, Hint, Class, NeedsConfirm
$script:ScreenKeyMap = @{
    "Launchers" = @{
        Handler = "Handle-DashboardKey"; List = $true; Horizontal = $false; Nav = "select"; EnterHint = "run"; EscHint = ""; CanRemove = $true
        Keys = @(
            @{ Key = "c"; Action = "context"; HintKey = "c"; Hint = "context"; Class = "secondary" }
            @{ Key = "e"; Action = "edit"; HintKey = "e"; Hint = "edit"; Class = "secondary" }
            @{ Key = "n"; Action = "new"; HintKey = "n"; Hint = "new"; Class = "secondary" }
            @{ Key = "y"; Action = "copy"; HintKey = "y"; Hint = "copy"; Class = "secondary" }
            @{ Key = "r"; Action = "reload"; HintKey = "r"; Hint = "reload"; Class = "secondary" }
            @{ Key = "x"; Action = "stop"; HintKey = "x"; Hint = "stop"; Class = "secondary" }
        )
    }
    "Models" = @{
        Handler = "Handle-ModelsKey"; List = $true; Horizontal = $false; Nav = "select"; EnterHint = "edit"; EscHint = ""; CanRemove = $true
        Keys = @(
            @{ Key = "l"; Action = "auto-launchers"; HintKey = "l"; Hint = "auto launchers"; Class = "primary" }
            @{ Key = "y"; Action = "copy"; HintKey = "y"; Hint = "copy"; Class = "secondary" }
            @{ Key = "g"; Action = "all-models"; HintKey = "g"; Hint = "all models"; Class = "secondary" }
            @{ Key = "v"; Action = "pictures"; HintKey = "v"; Hint = "pictures"; Class = "secondary" }
            @{ Key = "c"; Action = "context"; HintKey = "c"; Hint = "context"; Class = "secondary" }
            @{ Key = "n"; Action = "new"; HintKey = "n"; Hint = "new"; Class = "secondary" }
            @{ Key = "o"; Action = "folder"; HintKey = "o"; Hint = "folder"; Class = "secondary" }
            @{ Key = "p"; Action = "file"; HintKey = "p"; Hint = "file"; Class = "secondary" }
            @{ Key = "t"; Action = "preset"; HintKey = "t"; Hint = "preset"; Class = "secondary" }
            @{ Key = "k"; Action = "cycle-ctx"; HintKey = "k"; Hint = "next ctx"; Class = "secondary" }
        )
    }
    "Build" = @{
        Handler = "Handle-BuildKey"; List = $true; Horizontal = $false; Nav = "scroll"; EnterHint = "next"; EscHint = ""
        Keys = @(
            @{ Key = "b"; Action = "build"; HintKey = "b"; Hint = "build"; Class = "primary" }
            @{ Key = "o"; Action = "tuned"; HintKey = "o"; Hint = "tuned"; Class = "secondary" }
            @{ Key = "n"; Action = "new-build"; HintKey = "n"; Hint = "new"; Class = "secondary" }
            @{ Key = "x"; Action = "clean-build"; HintKey = "x"; Hint = "delete build folder (asks)"; Class = "destructive"; NeedsConfirm = $true }
            @{ Key = "p"; Action = "pick-arch"; HintKey = "p"; Hint = "pick gpu"; Class = "primary" }
            @{ Key = "i"; Action = "pick-cpu"; HintKey = "i"; Hint = "pick cpu"; Class = "primary" }
            @{ Key = "c"; Action = "cuda-arch"; HintKey = "c"; Hint = "cuda"; Class = "secondary" }
            @{ Key = "j"; Action = "jobs"; HintKey = "j"; Hint = "jobs"; Class = "secondary" }
            @{ Key = "f"; Action = "build-folder"; HintKey = "f"; Hint = "folder"; Class = "secondary" }
            @{ Key = "k"; Action = "toolkit"; HintKey = "k"; Hint = "toolkit"; Class = "secondary" }
            @{ Key = "g"; Action = "generator"; HintKey = "g"; Hint = "gen"; Class = "secondary" }
            @{ Key = "v"; Action = "pictures"; HintKey = "v"; Hint = "pictures"; Class = "secondary" }
            @{ Key = "e"; Action = "extra"; HintKey = "e"; Hint = "extra"; Class = "secondary" }
            @{ Key = "u"; Action = "update-engine"; HintKey = "u"; Hint = "update engine"; Class = "secondary" }
            @{ Key = "r"; Action = "restart-model"; HintKey = "r"; Hint = "restart model"; Class = "secondary" }
            @{ Key = "l"; Action = "engine-list"; HintKey = "l"; Hint = "list"; Class = "secondary" }
        )
    }
    "Server" = @{
        Handler = "Handle-ServerKey"; List = $true; Horizontal = $false; Nav = "log"; EnterHint = "logs"; EscHint = ""
        Keys = @(
            @{ Key = "b"; Action = "browser"; HintKey = "b"; Hint = "chat page"; Class = "primary" }
            @{ Key = "r"; Action = "reload"; HintKey = "r"; Hint = "reload"; Class = "secondary" }
            @{ Key = "x"; Action = "stop"; HintKey = "x"; Hint = "stop"; Class = "secondary" }
        )
    }
    "Architecture" = @{
        Handler = "Handle-ArchKey"; List = $true; Horizontal = $false; Nav = "scroll"; EnterHint = "run"; EscHint = ""
        Keys = @(
            @{ Key = "e"; Action = "edit"; HintKey = "e"; Hint = "edit"; Class = "secondary" }
            @{ Key = "h/l"; Action = "model"; HintKey = "h/l"; Hint = "model"; Class = "secondary" }
        )
    }
    "Heat Map" = @{
        Handler = "Handle-ExpertsKey"; List = $true; Horizontal = $true; Nav = "layer"; HNav = "expert"; EnterHint = ""; EscHint = ""
        Keys = @(
            @{ Key = "f"; Action = "family"; HintKey = "f"; Hint = "family"; Class = "secondary" }
            @{ Key = "r"; Action = "reload"; HintKey = "r"; Hint = "reload"; Class = "secondary" }
            @{ Key = "h/l"; Action = "expert-move"; HintKey = "h/l"; Hint = "expert"; Class = "secondary" }
        )
    }
    "Logs" = @{
        Handler = "Handle-LogsKey"; List = $true; Horizontal = $true; Nav = "scroll"; HNav = "file"; EnterHint = "follow the end"; EscHint = ""; CanRemove = $true
        Keys = @(
            @{ Key = "r"; Action = "reload"; HintKey = "r"; Hint = "reload"; Class = "secondary" }
            @{ Key = "c"; Action = "clear-logs"; HintKey = "c"; Hint = "clear logs (asks)"; Class = "destructive"; NeedsConfirm = $true }
        )
    }
    "Settings" = @{
        Handler = "Handle-SettingsKey"; List = $true; Horizontal = $false; Nav = "scroll"; EnterHint = "cores"; EscHint = ""
        Keys = @(
            @{ Key = "r"; Action = "reset-lab"; HintKey = "r"; Hint = "reset lab (asks)"; Class = "destructive"; NeedsConfirm = $true }
            @{ Key = "p"; Action = "path-command"; HintKey = "p"; Hint = "command"; Class = "secondary" }
            @{ Key = "u"; Action = "update-engine"; HintKey = "u"; Hint = "update"; Class = "secondary" }
            @{ Key = "f"; Action = "build-source"; HintKey = "f"; Hint = "build src"; Class = "secondary" }
            @{ Key = "1-5"; Action = "restore"; HintKey = "1-5"; Hint = "restore"; Class = "secondary" }
            @{ Key = "t"; Action = "refresh"; HintKey = "t"; Hint = "refresh"; Class = "secondary" }
            @{ Key = "m"; Action = "migrate"; HintKey = "m"; Hint = "migrate"; Class = "secondary" }
            @{ Key = "o"; Action = "data"; HintKey = "o"; Hint = "data"; Class = "secondary" }
            @{ Key = "v"; Action = "engine-versions"; HintKey = "v"; Hint = "versions"; Class = "secondary" }
            @{ Key = "l"; Action = "toggle-run-logs"; HintKey = "l"; Hint = "run logs"; Class = "secondary" }
        )
    }
    "Editor" = @{
        Handler = "Handle-EditorKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "field"; EnterHint = "edit"; EscHint = "save + back"; CanRemove = $true
        Keys = @(
            @{ Key = "ctrl+s"; Action = "save"; HintKey = "ctrl+s"; Hint = "save"; Class = "primary" }
            @{ Key = "f"; Action = "pane"; HintKey = "f"; Hint = "pane"; Class = "secondary" }
            @{ Key = "t"; Action = "preset"; HintKey = "t"; Hint = "preset"; Class = "secondary" }
            @{ Key = "g"; Action = "reset-flags"; HintKey = "g"; Hint = "standard"; Class = "secondary" }
            @{ Key = "r"; Action = "run"; HintKey = "r"; Hint = "run"; Class = "primary" }
            @{ Key = "-/+"; Action = "step"; HintKey = "-/+"; Hint = "step"; Class = "secondary" }
        )
    }
    "EditorRef" = @{
        Handler = "Handle-EditorKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "flag"; EnterHint = "edit"; EscHint = "save + back"
        Keys = @(
            @{ Key = "ctrl+s"; Action = "save"; HintKey = "ctrl+s"; Hint = "save"; Class = "primary" }
            @{ Key = "f"; Action = "pane"; HintKey = "f"; Hint = "pane"; Class = "secondary" }
            @{ Key = "g"; Action = "reset-flags"; HintKey = "g"; Hint = "standard"; Class = "secondary" }
            @{ Key = "x"; Action = "clear-flag"; HintKey = "x"; Hint = "clear"; Class = "destructive" }
            @{ Key = "-/+"; Action = "step"; HintKey = "-/+"; Hint = "step"; Class = "secondary" }
        )
    }
    "Preset" = @{
        Handler = "Handle-PresetKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "preset"; EnterHint = "apply"; EscHint = "back"
        Keys = @(
            @{ Key = "space"; Action = "apply"; HintKey = "space"; Hint = "apply"; Class = "secondary" }
            @{ Key = "e"; Action = "edit-preset"; HintKey = "e"; Hint = "edit"; Class = "primary" }
            @{ Key = "n"; Action = "new-preset"; HintKey = "n"; Hint = "save current"; Class = "secondary" }
        )
    }
    "PresetEdit" = @{
        Handler = "Handle-PresetEditKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "field"; EnterHint = "edit"; EscHint = "back"
        Keys = @(
            @{ Key = "ctrl+s"; Action = "save"; HintKey = "ctrl+s"; Hint = "save"; Class = "primary" }
            @{ Key = "g"; Action = "reset"; HintKey = "g"; Hint = "standard"; Class = "secondary" }
            @{ Key = "-/+"; Action = "step"; HintKey = "-/+"; Hint = "step"; Class = "secondary" }
        )
    }
    "Picker" = @{
        Handler = "Handle-PickerKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "select"; EnterHint = "use"; EscHint = "cancel"
        Keys = @(
            @{ Key = "m"; Action = "type-path"; HintKey = "m"; Hint = "type path"; Class = "secondary" }
        )
    }
    "Context" = @{
        Handler = "Handle-ContextKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "move"; EnterHint = "apply"; EscHint = "cancel"
        Keys = @(
            @{ Key = "1-4"; Action = "pick"; HintKey = "1-4"; Hint = "pick"; Class = "secondary" }
            @{ Key = "space"; Action = "apply"; HintKey = "space"; Hint = "apply"; Class = "secondary" }
        )
    }
    "EngineList" = @{
        Handler = "Handle-EngineListKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "move"; EnterHint = "activate"; EscHint = "back"; CanRemove = $true
        Keys = @(
            @{ Key = "1-9"; Action = "pick"; HintKey = "1-9"; Hint = "activate"; Class = "primary" }
            @{ Key = "k"; Action = "keep"; HintKey = "k"; Hint = "keep"; Class = "secondary" }
        )
    }
    "ArchList" = @{
        Handler = "Handle-ArchListKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "move"; EnterHint = "apply"; EscHint = "back"
        Keys = @(
            @{ Key = "space"; Action = "toggle"; HintKey = "space"; Hint = "tick"; Class = "primary" }
            @{ Key = "k"; Action = "toolkit"; HintKey = "k"; Hint = "cuda"; Class = "secondary" }
        )
    }
    "IsaList" = @{
        Handler = "Handle-IsaListKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "move"; EnterHint = "apply"; EscHint = "back"
        Keys = @(
            @{ Key = "space"; Action = "toggle"; HintKey = "space"; Hint = "tick"; Class = "primary" }
        )
    }
    "MmprojList" = @{
        Handler = "Handle-MmprojListKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "move"; EnterHint = "use"; EscHint = "back"
        Keys = @()
    }
    "DraftList" = @{
        Handler = "Handle-DraftListKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "move"; EnterHint = "use"; EscHint = "back"
        Keys = @()
    }
    "SetupBrowse" = @{
        Handler = "Handle-SetupKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "move"; EnterHint = "open"; EscHint = "back"
        Keys = @(
            @{ Key = "c"; Action = "use-folder"; HintKey = "c"; Hint = "use this folder"; Class = "primary" }
            @{ Key = "v"; Action = "volumes"; HintKey = "v"; Hint = "volumes"; Class = "secondary" }
        )
    }
    "SetupFolder" = @{
        Handler = "Handle-SetupKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "select"; EnterHint = "scan"; EscHint = "skip"; CanRemove = $true
        Keys = @(
            @{ Key = "i"; Action = "insert-folder"; HintKey = "i"; Hint = "insert folder"; Class = "primary" }
            @{ Key = "x"; Action = "remove-folder"; HintKey = "x"; Hint = "remove (asks)"; Class = "destructive"; NeedsConfirm = $true }
            @{ Key = "m"; Action = "type-folder"; HintKey = "m"; Hint = "path"; Class = "secondary" }
            @{ Key = "c"; Action = "create-folder"; HintKey = "c"; Hint = "create"; Class = "secondary" }
        )
    }
    "SetupMatch" = @{
        Handler = "Handle-SetupKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "select"; EnterHint = "save"; EscHint = "back"
        Keys = @(
            @{ Key = "t"; Action = "try-match"; HintKey = "t"; Hint = "try match"; Class = "primary" }
            @{ Key = "r"; Action = "rescan"; HintKey = "r"; Hint = "rescan"; Class = "secondary" }
            @{ Key = "e"; Action = "edit"; HintKey = "e"; Hint = "edit"; Class = "secondary" }
            @{ Key = "p"; Action = "pick-file"; HintKey = "p"; Hint = "pick file"; Class = "secondary" }
            @{ Key = "m"; Action = "type-path"; HintKey = "m"; Hint = "path"; Class = "secondary" }
            @{ Key = "f"; Action = "folder"; HintKey = "f"; Hint = "folder"; Class = "secondary" }
        )
    }
    "Task" = @{
        Handler = "Handle-TaskKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "scroll"; EnterHint = ""; EscHint = "leave"
        Keys = @(
            @{ Key = "x"; Action = "cancel"; HintKey = "x"; Hint = "cancel (asks)"; Class = "destructive"; NeedsConfirm = $true }
            @{ Key = "r"; Action = "restart-model"; HintKey = "r"; Hint = "restart model"; Class = "secondary" }
        )
    }
    "Onboard" = @{
        Handler = "Handle-OnboardKey"; List = $false; Horizontal = $false; TabHint = $false; Nav = ""; EnterHint = "start"; EscHint = "later"
        Keys = @(
            @{ Key = "b"; Action = "rebuild"; HintKey = "b"; Hint = "rebuild"; Class = "secondary" }
            @{ Key = "c"; Action = "cuda-arch"; HintKey = "c"; Hint = "cuda"; Class = "secondary" }
            @{ Key = "j"; Action = "jobs"; HintKey = "j"; Hint = "jobs"; Class = "secondary" }
            @{ Key = "v"; Action = "pictures"; HintKey = "v"; Hint = "pictures"; Class = "secondary" }
            @{ Key = "k"; Action = "toolkit"; HintKey = "k"; Hint = "toolkit"; Class = "secondary" }
            @{ Key = "g"; Action = "generator"; HintKey = "g"; Hint = "gen"; Class = "secondary" }
            @{ Key = "f"; Action = "folder"; HintKey = "f"; Hint = "folder"; Class = "secondary" }
            @{ Key = "space"; Action = "start"; HintKey = "space"; Hint = "start"; Class = "secondary" }
        )
    }
    "CorePick" = @{
        Handler = "Handle-CorePickKey"; List = $true; Horizontal = $false; TabHint = $false; Nav = "move"; EnterHint = "apply and save"; EscHint = "cancel"
        Keys = @(
            @{ Key = "space"; Action = "toggle"; HintKey = "space"; Hint = "toggle"; Class = "primary" }
            @{ Key = "m"; Action = "mode"; HintKey = "m"; Hint = "mode"; Class = "secondary" }
            @{ Key = "r"; Action = "reset"; HintKey = "r"; Hint = "reset"; Class = "secondary" }
        )
    }
}

# The screen that owns the keys right now, from the lab's mode and tab.
function Get-ActiveKeyScreen {
    switch ($script:Mode) {
        "editor"  { if ("$($script:EdFocus)" -eq "ref") { return "EditorRef" } else { return "Editor" } }
        "preset"  { return "Preset" }
        "presetedit" { return "PresetEdit" }
        "picker"  { return "Picker" }
        "context" { return "Context" }
        "task"    { return "Task" }
        "onboard" { return "Onboard" }
        "setup"   {
            $stage = ""
            if ($script:Setup) { $stage = "$($script:Setup.Stage)" }
            if ($stage -eq "browse") { return "SetupBrowse" }
            if ($stage -eq "folder") { return "SetupFolder" }
            return "SetupMatch"
        }
    }
    if ($script:ArchPick) { return "ArchList" }
    if ($script:IsaPick) { return "IsaList" }
    if ($script:EnginePick) { return "EngineList" }
    if ($script:CorePick) { return "CorePick" }
    return "$($script:Tab)"
}

function Get-ScreenSection([string]$screen) {
    if ($script:ScreenKeyMap.ContainsKey($screen)) { return $script:ScreenKeyMap[$screen] }
    return $null
}

# All rows for one screen: its actions first, then the global law.
function Get-ScreenKeyMap([string]$screen) {
    $out = New-Object System.Collections.ArrayList
    $sec = Get-ScreenSection $screen
    if ($sec) {
        foreach ($row in @($sec.Keys)) { [void]$out.Add($row) }
    }
    foreach ($row in @($script:KeyGlobal)) { [void]$out.Add($row) }
    return @($out)
}

# Violations: reserved key used as an action, a duplicate on one screen, a
# missing handler, or a row with no hint key. Empty list means clean.
function Test-KeyLaw {
    $bad = New-Object System.Collections.ArrayList
    foreach ($name in @($script:ScreenKeyMap.Keys | Sort-Object)) {
        $sec = $script:ScreenKeyMap[$name]
        if (-not (Get-Command $sec.Handler -ErrorAction SilentlyContinue)) {
            [void]$bad.Add(($name + ": handler " + $sec.Handler + " does not exist"))
        }
        $seen = @{}
        foreach ($row in @($sec.Keys)) {
            $k = "$($row.Key)".ToUpperInvariant()
            if ($script:ReservedKeys -contains $k) {
                [void]$bad.Add(($name + ": action " + $row.Action + " uses reserved key " + $k))
            }
            if ($seen.ContainsKey($k)) {
                [void]$bad.Add(($name + ": key " + $k + " is bound twice"))
            }
            $seen[$k] = $true
            if (-not "$($row.HintKey)") {
                [void]$bad.Add(($name + ": action " + $row.Action + " has no hint key"))
            }
        }
        if ($sec.List -and -not $sec.Nav) {
            [void]$bad.Add(($name + ": list screen has no nav label"))
        }
        if ($sec.Horizontal -and -not $sec.HNav) {
            [void]$bad.Add(($name + ": horizontal screen has no a/d label"))
        }
    }
    return @($bad)
}

function Get-KeyBindingCount {
    $n = @($script:KeyGlobal).Count
    foreach ($name in @($script:ScreenKeyMap.Keys)) { $n += @($script:ScreenKeyMap[$name].Keys).Count }
    return $n
}

# The hint line for one screen, in the fixed order: navigation, primary,
# secondary, destructive, escape, help.
function Get-ScreenHints([string]$screen, [int]$width = 0, [string[]]$redKeys = @(), [string[]]$hideKeys = @()) {
    $sec = Get-ScreenSection $screen
    $pairs = New-Object System.Collections.ArrayList
    $red = @($redKeys | Where-Object { $_ })
    $hide = @($hideKeys | Where-Object { $_ })
    if ($sec) {
        # A/D are tab keys only on a tab page. A modal screen that leaves them
        # unhandled says so with TabHint = $false, and the bar stays truthful.
        $tabHint = ($sec.TabHint -ne $false)
        if ($sec.List) {
            [void]$pairs.Add(@("w/s", $sec.Nav))
            if ($tabHint) { [void]$pairs.Add(@("a/d", "tab")) }
            if ($sec.Horizontal) { [void]$pairs.Add(@("h/l", $sec.HNav)) }
            [void]$pairs.Add(@("pgup/pgdn", "page"))
            [void]$pairs.Add(@("home/end", "ends"))
        } else {
            if ($tabHint) { [void]$pairs.Add(@("a/d", "tab")) }
        }
        if ("$($sec.EnterHint)") { [void]$pairs.Add(@("enter", $sec.EnterHint)) }
        foreach ($class in @("primary", "secondary", "destructive")) {
            foreach ($row in @($sec.Keys)) {
                if ("$($row.Class)" -eq $class -and "$($row.HintKey)" -and -not ($hide -contains "$($row.HintKey)")) {
                    $col = ""
                    if ($red -contains "$($row.HintKey)") { $col = $script:Bad }
                    [void]$pairs.Add(@("$($row.HintKey)", "$($row.Hint)", $col))
                }
            }
        }
        if ($sec.CanRemove) { [void]$pairs.Add(@("del", "remove (asks)")) }
        if ("$($sec.EscHint)") { [void]$pairs.Add(@("esc", $sec.EscHint)) }
        # X stops the running model. It is the one key that belongs on pages
        # that do not otherwise name it; Build's X cleans a folder and the
        # modal screens have their own, so those keep their own meaning.
        $hasX = @($sec.Keys | Where-Object { "$($_.HintKey)" -eq "x" }).Count -gt 0
        $xPages = @("Models", "Architecture", "Heat Map", "Logs", "Settings")
        if (-not $hasX -and ($xPages -contains $screen)) {
            $live = $false
            try { $live = [bool](Get-ServerInfoCached).Running } catch { }
            if ($live) { [void]$pairs.Add(@("x", "stop")) }
        }
    }
    [void]$pairs.Add(@("?", "keys"))
    # The help key is the law. When the bar overflows, drop the pair just before
    # it and try again, so lower-value hints go before "? keys" ever does.
    $list = New-Object System.Collections.ArrayList
    foreach ($p in $pairs) { [void]$list.Add($p) }
    $line = Hints @($list) $width
    while ($width -gt 0 -and $list.Count -gt 1 -and -not ((Vis $line).Contains("? keys"))) {
        $list.RemoveAt($list.Count - 2)
        $line = Hints @($list) $width
    }
    return $line
}

# Plain rows for the help screen: the global law, then this screen's actions.
function Get-HelpLines([string]$screen) {
    $rows = New-Object System.Collections.ArrayList
    [void]$rows.Add(@("w / s, up / down", "move up and down; scroll a page"))
    [void]$rows.Add(@("a / d, left / right", "previous tab and next tab"))
    [void]$rows.Add(@("h / l", "move sideways where the screen has that axis"))
    [void]$rows.Add(@("pgup / pgdn", "move or scroll by one page"))
    [void]$rows.Add(@("home / end", "first and last item; top and bottom"))
    [void]$rows.Add(@("enter", "open, run, apply, save or toggle the selected thing"))
    [void]$rows.Add(@("esc, backspace", "back one level or cancel; backspace edits text while typing"))
    [void]$rows.Add(@("y / n", "answer a question; n and esc mean no"))
    [void]$rows.Add(@("del", "remove the selected thing; always asks first"))
    [void]$rows.Add(@("tab / shift+tab", "next / previous tab; it loops"))
    [void]$rows.Add(@("? ", "this list"))
    [void]$rows.Add(@("q", "quit the lab; stops the model it started"))
    [void]$rows.Add(@("editor: f", "switch between the field and flag panes"))
    $sec = Get-ScreenSection $screen
    if ($sec) {
        [void]$rows.Add("")
        [void]$rows.Add(@("SCREEN", "$screen"))
        $nav = @()
        if ($sec.List) { $nav += "w/s " + $sec.Nav }
        if ($sec.Horizontal) { $nav += "a/d " + $sec.HNav }
        if ($nav.Count -gt 0) { [void]$rows.Add(@("move", ($nav -join ", "))) }
        if ("$($sec.EnterHint)") { [void]$rows.Add(@("enter", $sec.EnterHint)) }
        foreach ($row in @($sec.Keys)) {
            if ("$($row.HintKey)") { [void]$rows.Add(@("$($row.HintKey)", "$($row.Hint)")) }
        }
        if ("$($sec.EscHint)") { [void]$rows.Add(@("esc", $sec.EscHint)) }
    }
    return @($rows)
}

function Show-KeyCheck {
    $bad = @(Test-KeyLaw)
    Write-Host ("keys: " + (Get-KeyBindingCount) + " bindings, " + $bad.Count + " violations")
    foreach ($v in $bad) { Write-Host ("  " + $v) }
    return ($bad.Count -eq 0)
}

# The arch gate. One table drives every family, so these checks fail when the
# table, the preset file or the engine's KV list disagree.
function Show-ArchCheck {
    $script:ArchChecks = 0
    $script:ArchBad = 0
    function CheckA([string]$what, [bool]$ok) {
        $script:ArchChecks = 1 + [int]$script:ArchChecks
        if (-not $ok) {
            Write-Host ("FAIL " + $what)
            $script:ArchBad = 1 + [int]$script:ArchBad
        }
    }
    $rows = @(Get-ArchTable)
    $fams = @()
    foreach ($r in $rows) { $fams += "$($r.Family)" }
    CheckA "the arch table has exactly three families" ($rows.Count -eq 3)
    $uniq = @($fams | Sort-Object -Unique)
    CheckA "every family name is present and unique" (($uniq.Count -eq $rows.Count) -and ($fams -notcontains ""))
    $seenArch = @()
    foreach ($r in $rows) {
        $fam = "$($r.Family)"
        $aliases = @($r.Archs)
        CheckA ("family " + $fam + " has a name") ($fam -ne "")
        CheckA ("family " + $fam + " names at least one GGUF arch") ($aliases.Count -gt 0)
        foreach ($a in $aliases) {
            CheckA ("arch " + $a + " is claimed once") ($seenArch -notcontains $a)
            $seenArch += $a
            $got = Get-FamilyForArch $a
            CheckA ("arch " + $a + " maps to " + $fam) ($got -eq $fam)
            CheckA ("arch " + $a + " maps to a known family") ($fams -contains $got)
        }
        $kvs = @($r.KvFormats)
        CheckA ("family " + $fam + " has q4_0 first") (($kvs.Count -gt 0) -and ($kvs[0] -eq "q4_0"))
        CheckA ("family " + $fam + " says whether its template keeps thinking") (($r.ContainsKey("PreserveThinking")) -and ($r.PreserveThinking -is [bool]))
        $accepted = @(Get-ArchKvAccepted)
        foreach ($kv in $kvs) {
            CheckA ("KV " + $kv + " for " + $fam + " is one the engine takes") ($accepted -contains $kv)
        }
    }
    $file = Get-PresetFile
    $presets = @()
    if ($file) { $presets = @(Read-JsonArray $file) }
    CheckA "the preset file is readable" ($presets.Count -gt 0)
    foreach ($pf in @($presets | ForEach-Object { "$($_.family)" } | Sort-Object -Unique)) {
        $got = Get-ArchFamily $pf
        CheckA ("preset family " + $pf + " has a registry row") ($got -ne "")
        CheckA ("preset family " + $pf + " resolves to a known family") ($fams -contains $got)
    }
    # Every lane must be in the one list. Entry 1 is this card, so a user on any
    # supported card is two keys from a build: p, Enter.
    $probe = [pscustomobject]@{ Arch = "86"; ArchReal = "86-real"; GPU = "RTX 3070" }
    $choices = @(Get-ArchChoices $probe)
    CheckA "arch list starts with this card" ("$($choices[0][1])" -eq "86-real")
    $laneKeys = @($choices | Select-Object -Skip 1 | ForEach-Object { "$($_[1])" })
    CheckA "arch list names no lane twice" ((@($laneKeys | Sort-Object -Unique)).Count -eq $laneKeys.Count)
    foreach ($lane in @("60", "61", "70", "75", "80", "86", "89", "90", "100", "103", "120", "121")) {
        CheckA ("arch list covers " + $lane) (@($laneKeys | Where-Object { $_ -match ("^" + $lane + "(-|$)") }).Count -gt 0)
    }
    foreach ($lane in @("72", "110")) {
        CheckA ("arch list drops " + $lane) (@($laneKeys | Where-Object { $_ -match ("^" + $lane + "(-|$)") }).Count -eq 0)
    }
    # One build, one CUDA toolkit: a Pascal/Volta lane and a Blackwell/RTX 50
    # lane can never share it. The middle lanes work on either.
    CheckA "a pascal lane conflicts with a blackwell lane" ("$(Get-ArchPickConflict '60-real' @('120-real'))" -ne "")
    CheckA "a pascal lane conflicts with a b100 lane" ("$(Get-ArchPickConflict '60-real' @('100-real'))" -ne "")
    CheckA "a middle lane joins cuda 12" ("$(Get-ArchPickConflict '86-real' @('60-real'))" -eq "")
    CheckA "a middle lane joins cuda 13" ("$(Get-ArchPickConflict '86-real' @('120-real'))" -eq "")
    CheckA "gb10 is picked alone" ("$(Get-ArchPickConflict '121-real' @('120-real'))" -ne "")
    CheckA "gb10 alone is accepted" ("$(Get-ArchPickConflict '121-real' @())" -eq "")
    CheckA "a cuda 12 set is accepted" ("$(Get-ArchSetConflict @('60-real', '70-real', '86-real'))" -eq "")
    CheckA "a cross-toolkit set is refused" ("$(Get-ArchSetConflict @('60-real', '120-real'))" -ne "")
    # The CPU list: every floor the engine can build for, plus auto, with both
    # vendors named so nobody has to guess which AMD or Intel part runs it.
    $isaChoices = @(Get-IsaChoices $null)
    CheckA "cpu list starts with auto" ("$($isaChoices[0][1])" -eq "auto")
    $isaVals = @($isaChoices | Select-Object -Skip 1 | ForEach-Object { "$($_[1])" })
    foreach ($f in @("avx512", "avx2", "avx", "none")) {
        CheckA ("cpu list covers " + $f) ($isaVals -contains $f)
    }
    CheckA "cpu list names no floor twice" ((@($isaVals | Sort-Object -Unique)).Count -eq $isaVals.Count)
    $isaNotes = @($isaChoices | Select-Object -Skip 1 | ForEach-Object { "$($_[2])" }) -join " "
    CheckA "cpu list names Intel and AMD" (($isaNotes -match "Intel") -and ($isaNotes -match "AMD"))
    # Every lane the engine builds for has a row in the lab's lane table, and the
    # three CUDA 12-only lanes say so. The run warning and the build advice both
    # read that table, so a lane without a row would start with no advice at all.
    foreach ($lane in @("60", "61", "70", "75", "80", "86", "89", "90", "100", "103", "120", "121")) {
        CheckA ("lane table covers " + $lane) ($null -ne (Get-GpuLane $lane))
    }
    foreach ($lane in @("60", "61", "70")) {
        CheckA ("lane " + $lane + " stops at CUDA 12.9") ((Get-GpuLaneCuda $lane) -eq "12.9")
    }
    CheckA "lane 86 is still current" ((Get-GpuLaneCuda "86") -eq "current")
    CheckA "lane 61 prefers q8_0" ("$(Get-GpuLaneKvNote '61' 'q4_0')" -ne "")
    CheckA "lane 86 gives no kv advice" ("$(Get-GpuLaneKvNote '86' 'q4_0')" -eq "")
    CheckA "lane 61 advice is marked not measured" ("$(Get-GpuLaneKvNote '61' 'q4_0')" -match "not measured")
    CheckA "lane 60 warns on q8_0 at 131072" ("$(Get-GpuLaneKvNote '60' 'q8_0' 131072)" -ne "")
    CheckA "lane 60 warns on fp16 at 131072" ("$(Get-GpuLaneKvNote '60' 'fp16' 131072)" -ne "")
    CheckA "lane 60 q8_0 warning is a warning" (Test-GpuLaneKvWarn "60" "q8_0" 131072)
    CheckA "lane 61 advice is not a warning" (-not (Test-GpuLaneKvWarn "61" "q4_0" 0))
    CheckA "lane 100 names the a/f target" ("$(Get-GpuLaneNote '100')" -match "a/f")
    CheckA "lane 100 shows the engine toolkit floor" ("$(Get-GpuLaneToolkitDrift '100')" -ne "")
    CheckA "lane 86 shows no toolkit drift" ("$(Get-GpuLaneToolkitDrift '86')" -eq "")
    CheckA "inkling 2 refuses batch and slots" (-not [bool](Get-ArchRow "inkling2").Batch)
    CheckA "qwen 3.6 takes batch and slots" ([bool](Get-ArchRow "qwen35moe").Batch)
    $im = [pscustomobject]@{ arch = "inkling2"; family = "inkling2" }
    $bav = Get-FlagAvailabilityCore $im (Get-FlagRowByName "--batch")
    CheckA "the batch row says why on inkling 2" ((@($bav.Ok) -contains $false) -and ("$($bav.Why)" -ne ""))
    $qm = [pscustomobject]@{ arch = "qwen35moe"; family = "qwen36" }
    CheckA "the batch row is usable on qwen 3.6" ([bool](Get-FlagAvailabilityCore $qm (Get-FlagRowByName "--batch")).Ok)
    CheckA "lane 72 has no row" ($null -eq (Get-GpuLane "72"))
    CheckA "lane 86-real is lane 86" ((Get-GpuLane "86-real").Cc -eq "86")
    $ok = ([int]$script:ArchBad -eq 0)
    if ($ok) { Write-Host ("archs ok: " + [int]$script:ArchChecks + " checks") }
    else { Write-Host ("archs failed: " + [int]$script:ArchBad + " of " + [int]$script:ArchChecks) }
    return $ok
}

# Print the per-screen matrix and fail on any duplicate or reserved action.
function Show-KeyMatrix {
    $bad = @(Test-KeyLaw)
    foreach ($name in @($script:ScreenKeyMap.Keys | Sort-Object)) {
        $sec = $script:ScreenKeyMap[$name]
        Write-Host ("[" + $name + "]")
        if ($sec.List) { Write-Host ("  w/s,up/down -> " + $sec.Nav) }
        if ($sec.Horizontal) { Write-Host ("  a/d,left/right -> " + $sec.HNav) }
        if ($sec.List) { Write-Host "  pgup/pgdn -> page; home/end -> ends" }
        if ("$($sec.EnterHint)") { Write-Host ("  enter -> " + $sec.EnterHint) }
        foreach ($row in @($sec.Keys)) {
            Write-Host ("  " + $row.Key + " -> " + $row.Action + $(if ($row.NeedsConfirm) { " (asks)" } else { "" }))
        }
        if ("$($sec.EscHint)") { Write-Host ("  esc/backspace -> " + $sec.EscHint) }
    }
    Write-Host ("keys: " + (Get-KeyBindingCount) + " bindings, " + $bad.Count + " violations")
    foreach ($v in $bad) { Write-Host ("  " + $v) }
    return ($bad.Count -eq 0)
}
