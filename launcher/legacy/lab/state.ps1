# HyperStrata lab - shared state.

# Main tabs read left to right. Settings is pinned to the far right of the bar
# and is not part of this list, so it never moves when a page is added.
$script:Tabs     = @("Build", "Models", "Launchers", "Server", "Heat Map", "Architecture", "Logs")
$script:TabsRight = @("Settings")
$script:TabShort = @("Build", "Models", "Launch", "Server", "Heat", "Arch", "Logs")
$script:Tab      = "Launchers"
$script:RateSamples = @()
$script:PresetSel = 0
$script:Mode     = "tab"
$script:Focus    = "body"
$script:Quit     = $false
$script:Prev     = @()
$script:PrevW    = 0
$script:PrevH    = 0
$script:Toast    = $null
$script:Cat      = $null
$script:Build    = $null
$script:Specs    = $null
$script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }
$script:Pending   = $null
$script:LaunchPrep = $null
$script:EngineWarm = $false
$script:EngineWarmProc = $null
$script:EngineWarmAt = $null
$script:TraceLast = 0
$script:Live     = $null
$script:LiveAt   = [datetime]::MinValue
$script:HistTok  = @()
$script:HistGpu  = @()
$script:ReadyAt  = [datetime]::MinValue
$script:ReadyMap = @{}
$script:LogsAt   = [datetime]::MinValue
$script:LogFiles = @()
$script:UpdAt    = [datetime]::MinValue
$script:UpdSrc   = @()
$script:UpdBak   = @()
$script:HeatCache = @{ File = ""; At = [datetime]::MinValue; Data = $null }
$script:CatalogForBoot = $null
$script:Lay = $null

$script:DashSel   = 0
$script:ModelSel  = 0
$script:PickSel   = 0
$script:LogSel    = 0
$script:UpdSel    = 0
$script:BuildOff  = 0
$script:Field     = 0
$script:EditIndex = -1
$script:ExpL      = 0
$script:ExpE      = 0
$script:ExpTop    = 0
$script:ExpLeft   = 0
$script:ExpFam    = 0

$script:SettingsSel  = 0
$script:SettingsRows = @()
$script:SettingsHits = @()
$script:CorePick     = $false
$script:CoreMode     = "cores"
$script:CoreSel      = @()
$script:ThreadSel    = @()
$script:CoreCursor   = 0
$script:CoreBackup   = @()
$script:CoreSource   = "missing"
$script:CpuTopo      = $null
$script:PinningAvailable = $true
$script:PinningReason = ""
$script:LogPreview   = $null
$script:LogRowsCache = $null
$script:LogRowsOff   = 0
$script:LogRowsShown = 1
$script:LogOpen      = $false
$script:LogListShown = 1
$script:LogStatCache = @{}
$script:HelpOpen     = $false
$script:ForceW       = 0
$script:ForceH       = 0
$script:EngineInfo   = $null
$script:EngineInfoAt = [datetime]::MinValue

$script:Confirm = $null
$script:Edit   = $null
$script:Picker  = $null
$script:Task    = $null
$script:TaskSeq = 0
$script:TaskOff = 0
$script:TaskFollow = $true
$script:Setup = $null
$script:FirstRun = $false
$script:RunTail = @{ File = ""; Len = [long]0; Rest = ""; Lines = @() }
$script:RunTailAt = [datetime]::MinValue
$script:RunTap = $null
$script:EngineFlagCache = $null
$script:RunBlockCache = @{}
$script:RunTapAt = [datetime]::MinValue
$script:LiveReq = $null
$script:HeatRun = ""
$script:MigratePlan = $null
$script:MigrateReport = ""
$script:MigrateNotes = @()

$script:T0 = Get-Date

# A toast is the status line's left text. The newest one stays until the next
# key press, so a save or a repair confirmation is never lost while the user is
# reading it; a new toast replaces it, and the clock keeps its cell on the right.
function Toast([string]$text) { $script:Toast = @{ Text = $text; At = (Get-Date) } }
function Toast-Fresh {
    # A toast lives six seconds, or until the next key. A message that outlives
    # its event starts to read as current state, which it is not.
    if (-not $script:Toast) { return $false }
    try { if (((Get-Date) - $script:Toast.At).TotalSeconds -gt 6) { return $false } } catch { }
    return $true
}
function Clear-Toast { $script:Toast = $null }

# The key dispatcher lives in input.ps1, which is loaded after this file, so the
# clear is attached to the live Handle-Key once the first frame is painted.
# The wrapper is installed once; a test that swaps Handle-Key for a local stub
# keeps its own stub, because a local function shadows the script one.
$script:ToastKeyOn = $false
$script:ToastKeyInner = $null
function Enable-ToastKeyClear {
    if ($script:ToastKeyOn) { return }
    $cur = Get-Item function:Handle-Key -ErrorAction SilentlyContinue
    if (-not $cur) { return }
    $script:ToastKeyInner = $cur.ScriptBlock
    $script:ToastKeyOn = $true
    Set-Item -Path function:script:Handle-Key -Value {
        param($k)
        Clear-Toast
        & $script:ToastKeyInner $k
    }
}

function Val($obj, [string]$path, $def) {
    try {
        $v = $obj
        foreach ($p in $path.Split('.')) {
            if ($null -eq $v) { return $def }
            $v = $v.$p
        }
        if ($null -eq $v) { return $def }
        return $v
    } catch { return $def }
}
function Fmt($v, [int]$d) {
    if ($null -eq $v -or "$v" -eq "") { return "-" }
    try { return ([double]$v).ToString("F" + $d) } catch { return "-" }
}
function Bar([double]$frac, [int]$w) {
    if ($frac -lt 0) { $frac = 0 }
    if ($frac -gt 1) { $frac = 1 }
    $n = [int][Math]::Round($frac * $w)
    if ($n -gt $w) { $n = $w }
    return ($script:Block * $n) + ("." * ($w - $n))
}
function Bar-Color([double]$frac) {
    if ($frac -ge 0.85) { return $script:Bad }
    if ($frac -ge 0.6) { return $script:Warn }
    return $script:Ok
}
function Spark($vals, [int]$w) {
    if ($w -lt 1) { return "" }
    $src = @()
    if ($vals) { $src = @($vals) }
    if ($src.Count -gt $w) { $src = @($src | Select-Object -Last $w) }
    $max = 1.0
    foreach ($v in $src) { if ([double]$v -gt $max) { $max = [double]$v } }
    $s = ""
    foreach ($v in $src) {
        $i = [int][Math]::Round(([double]$v / $max) * 7)
        if ($i -lt 0) { $i = 0 }
        if ($i -gt 7) { $i = 7 }
        $s += $script:SparkChars[$i]
    }
    if ($s.Length -lt $w) { $s = ("." * ($w - $s.Length)) + $s }
    if ($s.Length -gt $w) { $s = $s.Substring($s.Length - $w) }
    return $s
}
