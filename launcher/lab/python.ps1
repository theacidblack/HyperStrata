# HyperStrata lab - the private Python for the server and its tools.
#
# The server needs jinja2 for the model's chat template; the tokenizer tool needs
# regex; pictures add Pillow, and the RAM warning reads psutil when it is there.
# A venv keeps those packages in one folder inside the lab data, so nothing is
# added to the Python installed on this PC. Deleting the folder removes them all.
#
# The folder holds a stamp of requirements.txt. When that file changes, the stamp
# no longer matches and the lab offers to install again.

$script:VenvOk = $null
$script:VenvKey = ""

function Get-VenvDir {
    if (-not $LabHome) { return "" }
    return (Join-Path $LabHome "venv")
}

function Get-VenvPython {
    $d = Get-VenvDir
    if (-not $d) { return "" }
    if (Test-LabWindows) { return (Join-Path $d "Scripts\python.exe") }
    return (Join-Path $d "bin/python")
}

function Get-VenvScripts {
    $d = Get-VenvDir
    if (-not $d) { return "" }
    if (Test-LabWindows) { return (Join-Path $d "Scripts") }
    return (Join-Path $d "bin")
}

function Get-VenvStampFile {
    $d = Get-VenvDir
    if (-not $d) { return "" }
    return (Join-Path $d "hyper-requirements.txt")
}

# The requirements.txt this tree ships, hashed. Empty when the file is missing.
function Get-RequirementsHash {
    $f = Join-Path $Root "requirements.txt"
    if (-not (Test-Path -LiteralPath $f)) { return "" }
    try { return (Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash } catch { return "" }
}

# True when the private Python exists and was built from this requirements.txt.
# This reads files only, so it is cheap enough to call on every paint.
function Test-LabVenv {
    $py = Get-VenvPython
    if (-not $py -or -not (Test-Path -LiteralPath $py)) { return $false }
    $want = Get-RequirementsHash
    if (-not $want) { return $false }
    $stamp = Get-VenvStampFile
    if (-not (Test-Path -LiteralPath $stamp)) { return $false }
    try {
        if (((Get-Content -LiteralPath $stamp -Raw) -as [string]).Trim() -ne $want) { return $false }
    } catch { return $false }
    return $true
}

# A tool the venv may carry (cmake, ninja from requirements.txt), else "".
function Get-VenvTool([string]$name) {
    $s = Get-VenvScripts
    if (-not $s) { return "" }
    foreach ($ext in @(".exe", "")) {
        $p = Join-Path $s ($name + $ext)
        if (Test-Path -LiteralPath $p) { return $p }
    }
    return ""
}

# The Python on this PC, or "" when there is none. The Microsoft Store stub in
# WindowsApps opens the Store instead of running Python, so it never counts.
function Get-SystemPython {
    $names = @("python", "py")
    if (-not (Test-LabWindows)) { $names = @("python3", "python") }
    foreach ($n in $names) {
        $c = Get-Command $n -ErrorAction SilentlyContinue
        if ($c -and "$($c.Source)" -and "$($c.Source)" -notmatch 'WindowsApps') { return "$($c.Source)" }
    }
    return ""
}

# The interpreter every launcher and tool uses: the private one when it is ready.
function Get-LabPython {
    if (Test-LabVenv) { return (Get-VenvPython) }
    $sys = Get-SystemPython
    if ($sys) { return $sys }
    return "python"
}

# The packages the server and its tools cannot run without: jinja2 renders the
# model's chat template, regex tokenizes, Pillow reads pictures.
$script:VenvCore = @("jinja2", "regex", "PIL")
$script:SysChecked = ""
$script:SysMissing = @()

# The core packages one interpreter is missing, by module name. One process, so
# the answer costs a fraction of a second.
function Get-MissingModules([string]$exe) {
    if (-not $exe) { return @($script:VenvCore) }
    $code = "import importlib.util as u; print(','.join([m for m in ('jinja2','regex','PIL') if u.find_spec(m) is None]))"
    try { $out = & $exe -c $code 2>$null } catch { return @($script:VenvCore) }
    $txt = (@($out) -join " ").Trim()
    if (-not $txt) { return @() }
    return @($txt -split ',' | Where-Object { "$_".Trim() } | ForEach-Object { "$_".Trim() })
}

# The core packages the Python on this PC is missing. Empty means that Python is
# already enough and no private folder is needed.
function Get-SystemMissing {
    $sys = Get-SystemPython
    if (-not $sys) { return @("python") }
    if ($script:SysChecked -eq $sys) { return @($script:SysMissing) }
    $script:SysMissing = @(Get-MissingModules $sys)
    $script:SysChecked = $sys
    return @($script:SysMissing)
}

function Get-SetupFile {
    if (-not $LabHome) { return "" }
    return (Join-Path $LabHome "setup.json")
}

function Get-LabSetup {
    $out = @{ python = ""; at = "" }
    $f = Get-SetupFile
    if (-not $f -or -not (Test-Path -LiteralPath $f)) { return $out }
    try {
        $j = Get-Content -LiteralPath $f -Raw -ErrorAction Stop | ConvertFrom-Json
        if ($j -and "$($j.python)") { $out.python = "$($j.python)" }
        if ($j -and "$($j.at)") { $out.at = "$($j.at)" }
    } catch { }
    return $out
}

function Save-LabSetup([string]$python) {
    $f = Get-SetupFile
    if (-not $f) { return }
    $o = [ordered]@{ python = "$python"; at = (Get-Date).ToString("yyyy-MM-ddTHH:mm:ss") }
    try { $o | ConvertTo-Json | Set-Content -LiteralPath $f -Encoding UTF8 -ErrorAction Stop } catch { }
}

# The user said no to the private Python. Kept, so the prompt does not return on
# every start; Settings can ask again.
function Set-PythonDeclined {
    Save-LabSetup "system"
}

function Set-PythonPrivate {
    Save-LabSetup "venv"
}

# True while the first-start screen should offer the private Python. A Python on
# this PC that already has the packages answers the question by itself, and a user
# who once said no is not asked again.
function Test-NeedsVenvStep {
    if (Test-LabVenv) { return $false }
    if (@(Get-SystemMissing).Count -eq 0) { return $false }
    $s = Get-LabSetup
    return ("$($s.python)" -ne "system")
}

# One task: make the folder, install requirements.txt into it, prove the imports.
# It runs hidden through the task screen, so no console window appears.
function Start-LabVenvTask {
    if ($script:Task -and -not $script:Task.Done) { Toast "a task is already running"; return }
    $sys = Get-SystemPython
    if (-not $sys) {
        Toast "Python 3.11+ is not on PATH; install it with Add python.exe to PATH, then Enter again"
        return
    }
    $req = Join-Path $Root "requirements.txt"
    if (-not (Test-Path -LiteralPath $req)) { Toast "requirements.txt is missing from the tree"; return }
    $venv = Get-VenvDir
    $venvPy = Get-VenvPython
    $dir = Join-Path $LabHome "setup"
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $win = Test-LabWindows
    $bat = Join-Path $dir $(if ($win) { "python.bat" } else { "python.sh" })
    if ($win) {
        $lines = @(
            "@echo off",
            ('cd /d "' + $Root + '"'),
            "echo [stage] private Python for the lab",
            "echo the packages go into the lab folder, not into the Python on this PC",
            ('if exist "' + $venvPy + '" goto :packages'),
            ('"' + $sys + '" -m venv --system-site-packages "' + $venv + '"'),
            "if errorlevel 1 goto :nopython",
            "echo [stage] installing the packages",
            ":packages",
            ('"' + $venvPy + '" -m pip install --disable-pip-version-check --no-input --upgrade pip'),
            ('"' + $venvPy + '" -m pip install --disable-pip-version-check --no-input -r "' + $req + '"'),
            "if errorlevel 1 goto :nopip",
            ('"' + $venvPy + '" -c "import jinja2, regex"'),
            "if errorlevel 1 goto :nopip",
            "echo [stage] private Python ready"
        )
        $lines += @(
            "exit /b 0",
            ":nopython",
            "echo [ERROR] Python could not make the private environment.",
            "echo [ERROR] Press Esc to use your own Python, or install Python 3.11+ and try again.",
            "exit /b 1",
            ":nopip",
            "echo [ERROR] The packages did not install. Check the network, then press Enter to try again.",
            "echo [ERROR] Press Esc to use your own Python and install requirements.txt there instead.",
            "exit /b 1"
        )
        try { Set-Content -Path $bat -Value $lines -Encoding ASCII -ErrorAction Stop }
        catch { Toast ("could not write the setup script: " + $_.Exception.Message); return }
        $stage = @{ Kind = "proc"; Name = "python"; File = "cmd.exe"; Args = @("/c", $bat); Dir = $Root }
    } else {
        # The same steps in /bin/sh: make the venv only when it is missing, then
        # install the packages and prove the imports.
        $q = { param($v) Format-LabShellArg "$v" }
        $lines = @(
            "#!/bin/sh",
            ("cd " + (& $q $Root) + " || exit 1"),
            "echo [stage] private Python for the lab",
            "echo the packages go into the lab folder, not into the Python on this PC",
            ("if [ ! -x " + (& $q $venvPy) + " ]; then"),
            ("  " + (& $q $sys) + " -m venv --system-site-packages " + (& $q $venv) + " || {"),
            "    echo [ERROR] Python could not make the private environment.",
            "    echo [ERROR] Press Esc to use your own Python, or install Python 3.11+ and try again.",
            "    exit 1",
            "  }",
            "fi",
            "echo [stage] installing the packages",
            ((& $q $venvPy) + " -m pip install --disable-pip-version-check --no-input --upgrade pip"),
            ((& $q $venvPy) + " -m pip install --disable-pip-version-check --no-input -r " + (& $q $req) + " || {"),
            "  echo [ERROR] The packages did not install. Check the network, then press Enter to try again.",
            "  echo [ERROR] Press Esc to use your own Python and install requirements.txt there instead.",
            "  exit 1",
            "}",
            ((& $q $venvPy) + " -c 'import jinja2, regex' || {"),
            "  echo [ERROR] The packages did not install. Check the network, then press Enter to try again.",
            "  echo [ERROR] Press Esc to use your own Python and install requirements.txt there instead.",
            "  exit 1",
            "}",
            "echo [stage] private Python ready"
        )
        try { [IO.File]::WriteAllText($bat, (($lines -join "`n") + "`n"), (New-Object Text.UTF8Encoding $false)) }
        catch { Toast ("could not write the setup script: " + $_.Exception.Message); return }
        $stage = @{ Kind = "proc"; Name = "python"; File = "/bin/sh"; Args = @($bat); Dir = $Root }
    }
    $post = {
        $stamp = Get-VenvStampFile
        if ($stamp) {
            try { Set-Content -LiteralPath $stamp -Value (Get-RequirementsHash) -Encoding ASCII -ErrorAction Stop } catch { }
        }
        Set-PythonPrivate
        $script:VenvOk = $null
        if ($script:Onboard) {
            # A lab that already runs needs nothing more than the folder: it goes
            # back to its own page. A first start continues at the build.
            if ("$($script:Onboard.Only)" -eq "True") {
                $script:Onboard = $null
                $script:Mode = "tab"
                $script:Tab = "Launchers"
            } else {
                $script:Onboard.Step = "engine"
            }
        }
        Toast "private Python ready: nothing was added to your own Python"
    }.GetNewClosure()
    Start-Task "Making a private Python for the lab" @($stage) $post
    if ($script:Task) { $script:Task.Setup = $true }
}
