# HyperStrata lab - shared IO helpers and the index for the data layer.
# Each domain lives in its own file; this file loads them in order.

. (Join-Path $PSScriptRoot "engines.ps1")
. (Join-Path $PSScriptRoot "catalog.ps1")
. (Join-Path $PSScriptRoot "presets.ps1")
. (Join-Path $PSScriptRoot "modelargs.ps1")
. (Join-Path $PSScriptRoot "buildenv.ps1")
. (Join-Path $PSScriptRoot "serverproc.ps1")
. (Join-Path $PSScriptRoot "discovery.ps1")
. (Join-Path $PSScriptRoot "runconfig.ps1")

function Select-FileDialog([string]$start, [string]$filter, [string]$title) {
    # A modal dialog that opens behind the console is indistinguishable from a
    # hang. Say what is about to happen on the status row, give the dialog a
    # topmost owner so it comes to the front, then force the next frame.
    Show-StatusNow "opening the file dialog ..."
    $owner = $null
    try {
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
        Add-Type -AssemblyName System.Drawing -ErrorAction Stop
        $d = New-Object System.Windows.Forms.OpenFileDialog
        $d.Title = $title
        $d.Filter = $filter
        $d.CheckFileExists = $true
        $d.RestoreDirectory = $true
        if ($start) {
            $dir = Split-Path -Parent $start
            if ($dir -and (Test-Path -LiteralPath $dir)) { $d.InitialDirectory = $dir }
        }
        $owner = New-Object System.Windows.Forms.Form
        $owner.Text = "HyperStrata"
        $owner.TopMost = $true
        $owner.ShowInTaskbar = $false
        $owner.FormBorderStyle = [System.Windows.Forms.FormBorderStyle]::None
        $owner.StartPosition = [System.Windows.Forms.FormStartPosition]::CenterScreen
        $owner.ClientSize = New-Object System.Drawing.Size(1, 1)
        $owner.Show()
        [void]$owner.Activate()
        if ($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { return $d.FileName }
    } catch { } finally {
        if ($owner) { try { $owner.Close(); $owner.Dispose() } catch { } }
        Reset-LabPaint
    }
    return ""
}

# HyperStrata lab - catalog, hardware, build settings, server state and discovery.

# Run logs are opt-in. With them on, a run writes <id>.log and <id>.engine.log
# under the lab's logs folder and the Logs page lists them. With them off, the
# same two files live in a per-session temp folder so the Server page can show
# the live log, and they are removed when the run stops. Nothing is kept.
function Get-RunLogDir {
    if (Test-RunLogsOn) { return $Logs }
    return (Join-Path (Join-Path (Get-LabTemp) "HyperStrata") "lab-runs")
}

function Get-RunLogFile([string]$id) {
    if (-not $id) { return "" }
    return (Join-Path (Get-RunLogDir) ($id + ".log"))
}

function Get-EngineLogFile([string]$id) {
    if (-not $id) { return "" }
    return (Join-Path (Get-RunLogDir) ($id + ".engine.log"))
}

function Clear-RunTempLogs {
    # Only the temp store is cleared; a kept log is never removed by a stop.
    if (Test-RunLogsOn) { return }
    try {
        $dir = Get-RunLogDir
        if (Test-Path -LiteralPath $dir) { Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue }
    } catch { }
}

function Get-Heat($file) {
    $counts = @{}
    $layers = 0
    $experts = 0
    $total = [long]0
    if (-not $file -or -not (Test-Path $file)) { return @{ Counts = $counts; Layers = 0; Experts = 0; Total = 0 } }
    foreach ($line in Get-Content $file) {
        $p = $line -split '\s+'
        if ($p.Count -lt 3) { continue }
        $l = 0; $e = 0; $c = [long]0
        if (-not [int]::TryParse($p[0], [ref]$l)) { continue }
        if (-not [int]::TryParse($p[1], [ref]$e)) { continue }
        if (-not [long]::TryParse($p[2], [ref]$c)) { continue }
        if (-not $counts.ContainsKey($l)) { $counts[$l] = @{} }
        $counts[$l][$e] = $c
        if ($l + 1 -gt $layers) { $layers = $l + 1 }
        if ($e + 1 -gt $experts) { $experts = $e + 1 }
        $total += $c
    }
    return @{ Counts = $counts; Layers = $layers; Experts = $experts; Total = $total }
}


function Get-HeatColor($v) {
    $p = [math]::Min(1.0, [math]::Max(0.0, $v))
    if ($p -le 0.35) { $r = [int](180 * ($p / 0.35)); $g = [int](90 * ($p / 0.35)); $b = [int](10 * ($p / 0.35)) }
    elseif ($p -le 0.7) { $q = ($p - 0.35) / 0.35; $r = [int](180 + 60 * $q); $g = [int](90 + 110 * $q); $b = [int](10 + 20 * $q) }
    else { $q = ($p - 0.7) / 0.3; $r = [int](240 + 15 * $q); $g = [int](200 + 30 * $q); $b = [int](30 + 40 * $q) }
    return "$r;$g;$b"
}


# Every lab data file is written this way: the new text goes to <file>.tmp, the
# old file is copied to <file>.bak, then the temp file replaces the original.
# A failed write throws to the caller, which shows one sentence; it never exits
# the lab.
function Write-TextFileAtomic([string]$path, [string]$text) {
    if (-not $path) { throw "no file path to write" }
    $dir = Split-Path -Parent $path
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $tmp = $path + ".tmp"
    Set-Content -LiteralPath $tmp -Value $text -Encoding UTF8 -ErrorAction Stop
    if (Test-Path -LiteralPath $path) {
        Copy-Item -LiteralPath $path -Destination ($path + ".bak") -Force -ErrorAction Stop
    }
    Move-Item -LiteralPath $tmp -Destination $path -Force -ErrorAction Stop
}


# Parse one JSON file and say whether it was readable, without guessing. A
# missing file is not damage. The model list loader uses this so a half-written
# file is never treated as an empty catalog.
function Read-JsonFileState([string]$path) {
    $out = @{ Exists = $false; Ok = $false; Json = $null; Reason = "" }
    if (-not (Test-Path -LiteralPath $path)) { return $out }
    $out.Exists = $true
    try {
        $raw = Get-Content -LiteralPath $path -Raw -ErrorAction Stop
        if ([string]::IsNullOrWhiteSpace($raw)) { $out.Reason = "the file is empty"; return $out }
        $j = $raw | ConvertFrom-Json -ErrorAction Stop
        if ($null -eq $j) { $out.Reason = "the file holds no JSON"; return $out }
        $out.Json = $j
        $out.Ok = $true
    } catch {
        $out.Reason = "the JSON does not parse"
    }
    return $out
}
