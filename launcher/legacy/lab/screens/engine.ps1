# HyperStrata lab - engine install and source build.
#
# Building from source is the normal path: this release ships source only, with
# no prebuilt engine. Install is for an engine file you built or otherwise
# trust: the lab copies it over the installed engine. Nothing else moves: the
# model catalog, presets, tokenizer packs, expert profiles, logs and build
# settings stay exactly as they are. The old binary is saved to
# backup\hyper-<stamp>.exe first, so a rollback is one key away.

# The engine-versions sub-screen. It is not a tab: it opens over Settings or
# Build and closes back to the page that opened it.
$script:EnginePick = $false
$script:EngineSel = 0
$script:EngineListBack = "Launchers"

function Get-EngineInfoCached {
    $now = Get-Date
    if (($now - $script:EngineInfoAt).TotalSeconds -lt 2 -and $script:EngineInfo) { return $script:EngineInfo }
    $info = @{ Exists = $false; Path = $script:Engine; MB = 0; Built = ""; Full = "" }
    if (Test-Path -LiteralPath $script:Engine) {
        try {
            $e = Get-Item -LiteralPath $script:Engine
            $info.Exists = $true
            $info.Full = $e.FullName
            $info.MB = [math]::Round($e.Length / 1MB, 1)
            $info.Built = $e.LastWriteTime.ToString("dd MMM yyyy HH:mm")
        } catch { }
    }
    $script:EngineInfo = $info
    $script:EngineInfoAt = $now
    return $info
}

function Get-EngineBackups {
    return @(Get-ChildItem $BackupDir -Filter ("hyper-*" + $script:ExeSuffix) -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending)
}

function Save-CurrentEngine {
    if (-not (Test-Path -LiteralPath $EngineOut)) { return "" }
    if (-not (Test-Path -LiteralPath $BackupDir)) { New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null }
    $tag = Get-Date -Format "yyyyMMdd-HHmmss"
    $dest = Join-Path $BackupDir ("hyper-" + $tag + $script:ExeSuffix)
    Copy-Item -LiteralPath $EngineOut -Destination $dest -Force
    return $dest
}

# Plain words for the Authenticode state of a file. Never blocks: the owner
# builds local engines, so an unsigned file is shown, not refused.
function Get-EngineSignatureText([string]$path) {
    $text = "signature not checked"
    try {
        $sig = Get-AuthenticodeSignature -LiteralPath $path -ErrorAction Stop
        $st = "$($sig.Status)"
        if ($st -eq "Valid") {
            $text = "signature valid"
            $subject = ""
            if ($sig.SignerCertificate) { $subject = "$($sig.SignerCertificate.Subject)" }
            if ($subject -match 'CN=([^,]+)') { $text += ", signed by " + $Matches[1].Trim() }
        }
        elseif ($st -eq "NotSigned") { $text = "signature none (expected: this project is not code-signed)" }
        elseif ($st -eq "HashMismatch") { $text = "signature invalid: the file changed after signing" }
        elseif ($st -eq "NotTrusted") { $text = "signature not trusted: the certificate is not trusted on this PC" }
        elseif ($st -eq "UnknownError") { $text = "signature unknown: Windows could not read it" }
        else { $text = "signature not valid: " + $st }
    } catch { $text = "signature not checked" }
    return $text
}

# Name, size, SHA-256 and signature state for one engine file the user drops in.
# The data layer has its own Get-EngineFileIdentity for stored rows; this one
# keeps the full hash for the install record.
function Get-EngineInstallIdentity([string]$path) {
    $info = @{ Full = ""; Prefix = "(hash unreadable)"; SizeMB = 0; Built = ""; Sig = "signature not checked" }
    try {
        $item = Get-Item -LiteralPath $path -ErrorAction Stop
        $info.SizeMB = [math]::Round($item.Length / 1MB, 1)
        $info.Built = $item.LastWriteTime.ToString("dd MMM HH:mm")
    } catch { }
    try {
        $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
        $info.Full = $hash
        if ($hash.Length -ge 16) { $info.Prefix = $hash.Substring(0, 16) } else { $info.Prefix = $hash }
    } catch { }
    $info.Sig = Get-EngineSignatureText $path
    return $info
}

# One line per engine install in the lab data folder, so the full hash outlives
# the confirm screen and the toast.
function Write-EngineInstallNote([string]$what) {
    try {
        if (-not (Test-Path -LiteralPath $LabHome)) { New-Item -ItemType Directory -Path $LabHome -Force | Out-Null }
        $f = Join-Path $LabHome "engine-install.txt"
        $stamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
        Add-Content -LiteralPath $f -Value ($stamp + "  " + $what) -Encoding ASCII
    } catch { }
}

function Install-EngineFile([string]$src, $info) {
    if (-not $src -or -not (Test-Path -LiteralPath $src -PathType Leaf)) { Toast "that file does not exist"; return }
    if ((Split-Path -Leaf $src) -ne $script:ExeName) { Toast ("point to " + $script:ExeName + ", not a folder"); return }
    $same = $false
    try { $same = ((Resolve-Path -LiteralPath $src).Path -eq (Resolve-Path -LiteralPath $EngineOut).Path) } catch { }
    if ($same) { Toast "that is the installed engine already"; return }
    if (-not $info) { $info = Get-EngineInstallIdentity $src }
    $name = Split-Path -Leaf $src
    $saved = Save-CurrentEngine
    $dir = Split-Path -Parent $EngineOut
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    Copy-Item -LiteralPath $src -Destination $EngineOut -Force
    Set-LabExecutable $EngineOut
    $after = ""
    try { $after = (Get-FileHash -LiteralPath $EngineOut -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant() } catch { }
    if ($info.Full -and $after -ne $info.Full) {
        if ($saved) { Copy-Item -LiteralPath $saved -Destination $EngineOut -Force; Set-LabExecutable $EngineOut }
        Toast "the copied engine does not match its hash; the old engine was put back"
        Write-EngineInstallNote ("install refused: copy of " + $name + " did not match SHA-256 " + $info.Full)
        return
    }
    $script:Engine = $EngineOut
    $script:EngineFlagCache = $null
    $script:EngineInfoAt = [datetime]::MinValue
    $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }
    $msg = "engine updated from " + $name + "; sha-256 " + $info.Prefix + "; every setting kept"
    if ($saved) { $msg += "; the old engine is in backup" }
    Toast $msg
    Write-EngineInstallNote ("installed " + $name + " (" + $info.SizeMB + " MB, " + $info.Sig + ") SHA-256 " + $info.Full + " -> " + $EngineOut)
    Write-EngineInstallNote "note: keep this hash with your build; SmartScreen may ask you to allow the file"
    try {
        $flags = Get-EngineFlags
        if ($flags.Count -gt 0) { Toast ($msg + "; the new engine answers --help") }
        else { Toast ($msg + "; warning: the new engine did not print its flags") }
    } catch { }
}

function Request-EngineInstall([string]$path) {
    if (-not $path) { return }
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { Toast "that file does not exist"; return }
    $src = $path
    $item = Get-Item -LiteralPath $src
    $id = Get-EngineInstallIdentity $src
    $p = $src
    $act = { Install-EngineFile $p $id }.GetNewClosure()
    $text = "install " + $item.Name + " (" + $id.SizeMB + " MB, built " + $id.Built + ") as the engine? this is for an engine file you built or otherwise trust; this release ships source only, with no prebuilt engine; sha-256 " + $id.Prefix + "; " + $id.Sig + "; the current engine is saved first; models, presets and build settings stay"
    $script:Confirm = @{ Text = $text; Yes = $act }
}

function Request-EngineBuild([string]$src) {
    if (-not $src -or -not (Test-Path -LiteralPath $src -PathType Container)) { Toast "that folder does not exist"; return }
    if (-not (Test-Path -LiteralPath (Join-Path $src "CMakeLists.txt"))) { Toast "that folder has no CMakeLists.txt: pick an engine source"; return }
    $s = $src
    $leaf = Split-Path -Leaf $src
    $act = {
        [void](Save-CurrentEngine)
        Start-CmakeTask $s ("Building " + $leaf)
    }.GetNewClosure()
    $script:Confirm = @{ Text = ("build " + $leaf + " and replace the engine? the current engine is saved first; all settings stay"); Yes = $act }
}

# One update flow: a dropped folder, exe or zip. Nothing here writes the model
# catalog, the settings file, presets, packs, launchers or logs.
function Get-EngineExeInFolder([string]$dir) {
    foreach ($rel in @($script:ExeName, $script:EngineRel, $script:LegacyEngineRel, "bin/Release/" + $script:ExeName)) {
        $p = Join-Path $dir $rel
        if (Test-Path -LiteralPath $p -PathType Leaf) { return $p }
    }
    $dist = Join-Path $dir "dist"
    if (Test-Path -LiteralPath $dist -PathType Container) {
        $hit = @(Get-ChildItem -LiteralPath $dist -Filter $script:ExeName -File -Recurse -ErrorAction SilentlyContinue |
                 Sort-Object { $_.FullName.Length } | Select-Object -First 1)
        if ($hit.Count -gt 0) { return $hit[0].FullName }
    }
    return ""
}

# What the lab was given: source, a built engine, or neither. A folder with
# both builds the source, because an unzipped source tree usually carries an
# old build\hyper.exe; the exe is named in the confirm.
function Find-EngineUpdateTarget([string]$path) {
    $none = @{ Kind = "none"; Path = ""; Reason = ("that folder has no CMakeLists.txt and no " + $script:ExeName + ": pick an engine source, the engine file or a .zip") }
    if (-not $path) { $none.Reason = "no path was given"; return $none }
    $p = $path
    if (Test-Path -LiteralPath $p) {
        try { $p = (Resolve-Path -LiteralPath $p).Path } catch { }
    }
    if (-not (Test-Path -LiteralPath $p)) { $none.Reason = "that path does not exist: " + $p; return $none }
    $item = Get-Item -LiteralPath $p -Force
    if (-not $item.PSIsContainer) {
        if ((Split-Path -Leaf $p) -eq $script:ExeName) {
            return @{ Kind = "exe"; Path = $item.FullName; Reason = "" }
        }
        $none.Reason = "point to an engine folder, " + $script:ExeName + ", or a .zip"
        return $none
    }
    $dir = $item.FullName
    for ($depth = 0; $depth -le 3; $depth++) {
        $exe = Get-EngineExeInFolder $dir
        if (Test-Path -LiteralPath (Join-Path $dir "CMakeLists.txt") -PathType Leaf) {
            $reason = ""
            if ($exe) {
                $rel = $exe
                if ($rel.StartsWith($dir)) { $rel = $rel.Substring($dir.Length).TrimStart([char[]]@('\', '/')) }
                $reason = "this source folder also holds a built engine at " + $rel + "; the source is what will build"
            }
            return @{ Kind = "source"; Path = $dir; Reason = $reason }
        }
        if ($exe) { return @{ Kind = "exe"; Path = $exe; Reason = "" } }
        $kids = @(Get-ChildItem -LiteralPath $dir -Force -ErrorAction SilentlyContinue)
        $dirs = @($kids | Where-Object { $_.PSIsContainer -and $_.Name -ne "__MACOSX" })
        if ($depth -lt 3 -and $dirs.Count -eq 1) {
            $dir = $dirs[0].FullName
            continue
        }
        break
    }
    return $none
}

function Get-EngineUpdateFolder {
    $base = Join-Path $LabHome "updates"
    if (-not (Test-Path -LiteralPath $base)) { New-Item -ItemType Directory -Path $base -Force | Out-Null }
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $dest = Join-Path $base $stamp
    $n = 2
    while (Test-Path -LiteralPath $dest) { $dest = Join-Path $base ($stamp + "-" + $n); $n++ }
    New-Item -ItemType Directory -Path $dest -Force | Out-Null
    return $dest
}

function Invoke-EngineUpdateTarget($target) {
    if (-not $target) { return }
    $before = $script:Confirm
    if ($target.Kind -eq "source") { Request-EngineBuild $target.Path }
    elseif ($target.Kind -eq "exe") { Request-EngineInstall $target.Path }
    else { Toast $target.Reason; return }
    if ($script:Confirm -and -not [object]::ReferenceEquals($script:Confirm, $before)) {
        $text = $script:Confirm.Text + "; launchers, models, presets, packs, logs and settings are not touched"
        if ($target.Reason) { $text += "; " + $target.Reason }
        $script:Confirm.Text = $text
    }
}

# Drag-and-drop pastes a quoted path, so strip quotes and whitespace first.
function Update-EnginePath([string]$path) {
    $p = "$path".Trim()
    $p = $p.Trim([char]34).Trim([char]39).Trim()
    if (-not $p) { Toast "no engine path was given"; return }
    if (-not (Test-Path -LiteralPath $p)) { Toast ("that path does not exist: " + $p); return }
    $item = Get-Item -LiteralPath $p -Force
    if (-not $item.PSIsContainer -and [IO.Path]::GetExtension($p).ToLowerInvariant() -eq ".zip") {
        $dest = Get-EngineUpdateFolder
        try {
            Expand-Archive -LiteralPath $item.FullName -DestinationPath $dest -Force -ErrorAction Stop
        } catch {
            try { Remove-Item -LiteralPath $dest -Recurse -Force -ErrorAction SilentlyContinue } catch { }
            Toast ("the zip was not unpacked: " + $_.Exception.Message)
            return
        }
        Invoke-EngineUpdateTarget (Find-EngineUpdateTarget $dest)
        return
    }
    Invoke-EngineUpdateTarget (Find-EngineUpdateTarget $p)
}

# Small topmost window: drop a folder or file, or choose one. Returns "" when
# WinForms cannot load, so the caller can use the plain folder dialog.
function Select-UpdatePath {
    Show-StatusNow "opening the update dialog ..."
    $script:UpdatePicked = ""
    $oldTitle = ""
    try {
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
        Add-Type -AssemblyName System.Drawing -ErrorAction Stop
        try { $oldTitle = $Host.UI.RawUI.WindowTitle } catch { }
        $form = New-Object System.Windows.Forms.Form
        $form.Text = "Update the engine"
        $form.ClientSize = New-Object System.Drawing.Size(560, 200)
        $form.FormBorderStyle = [System.Windows.Forms.FormBorderStyle]::FixedDialog
        $form.MaximizeBox = $false
        $form.MinimizeBox = $false
        $form.StartPosition = [System.Windows.Forms.FormStartPosition]::CenterScreen
        $form.TopMost = $true
        $form.AllowDrop = $true

        $drop = New-Object System.Windows.Forms.Label
        $drop.Text = "Drag the engine folder or file here"
        $drop.SetBounds(18, 40, 520, 26)
        $drop.Font = New-Object System.Drawing.Font("Segoe UI", 12)
        $form.Controls.Add($drop)

        $line = New-Object System.Windows.Forms.Label
        $line.Text = "or use the buttons below"
        $line.SetBounds(18, 68, 520, 20)
        $form.Controls.Add($line)

        $btnFolder = New-Object System.Windows.Forms.Button
        $btnFolder.Text = "Choose folder..."
        $btnFolder.SetBounds(18, 140, 130, 30)
        $form.Controls.Add($btnFolder)

        $btnFile = New-Object System.Windows.Forms.Button
        $btnFile.Text = "Choose file..."
        $btnFile.SetBounds(158, 140, 130, 30)
        $form.Controls.Add($btnFile)

        $btnCancel = New-Object System.Windows.Forms.Button
        $btnCancel.Text = "Cancel"
        $btnCancel.SetBounds(430, 140, 110, 30)
        $form.Controls.Add($btnCancel)

        $dragEnter = {
            param($s, $e)
            if ($e.Data.GetDataPresent([System.Windows.Forms.DataFormats]::FileDrop)) {
                $e.Effect = [System.Windows.Forms.DragDropEffects]::Copy
            } else {
                $e.Effect = [System.Windows.Forms.DragDropEffects]::None
            }
        }.GetNewClosure()
        $dragDrop = {
            param($s, $e)
            $items = $e.Data.GetData([System.Windows.Forms.DataFormats]::FileDrop)
            if ($items -and $items.Count -gt 0) { $script:UpdatePicked = [string]$items[0] }
            $form.Close()
        }.GetNewClosure()
        foreach ($c in @($form, $drop, $line)) {
            $c.AllowDrop = $true
            $c.Add_DragEnter($dragEnter)
            $c.Add_DragDrop($dragDrop)
        }

        $pickFolder = {
            $d = New-Object System.Windows.Forms.FolderBrowserDialog
            $d.Description = "Choose the engine source folder or a built engine folder"
            $d.ShowNewFolderButton = $false
            if ($d.ShowDialog($form) -eq [System.Windows.Forms.DialogResult]::OK -and $d.SelectedPath) {
                $script:UpdatePicked = $d.SelectedPath
                $form.Close()
            }
        }.GetNewClosure()
        $pickFile = {
            $d = New-Object System.Windows.Forms.OpenFileDialog
            $d.Title = "Choose an engine file or a zip"
            $d.Filter = "Engine or archive (*.zip;*.exe)|*.zip;*.exe|Zip (*.zip)|*.zip|Engine (hyper.exe)|*.exe|All files (*.*)|*.*"
            $d.CheckFileExists = $true
            $d.RestoreDirectory = $true
            if ($d.ShowDialog($form) -eq [System.Windows.Forms.DialogResult]::OK) { $script:UpdatePicked = $d.FileName; $form.Close() }
        }.GetNewClosure()
        $cancel = { $script:UpdatePicked = ""; $form.Close() }.GetNewClosure()
        $btnFolder.Add_Click($pickFolder)
        $btnFile.Add_Click($pickFile)
        $btnCancel.Add_Click($cancel)
        $form.AcceptButton = $btnFolder
        $form.CancelButton = $btnCancel

        [void]$form.ShowDialog()
        $form.Dispose()
    } catch { return "" }
    finally {
        try { if ($oldTitle) { $Host.UI.RawUI.WindowTitle = $oldTitle } } catch { }
        try { $Host.UI.RawUI.FlushInputBuffer() } catch { }
        Reset-LabPaint
    }
    $out = "$script:UpdatePicked"
    $script:UpdatePicked = ""
    return $out
}

# Engine actions shared by the Engine page and Settings. W/A/S/D stay free for
# navigation, so the source build is F and the update flow is U.
function Use-EngineActions($kc) {
    if ($kc -eq "U") {
        $picked = Select-UpdatePath
        if ($picked) {
            Update-EnginePath $picked
        } else {
            $pick = Select-FolderDialog $Root
            if ($pick.Ok -and $pick.Path) { Update-EnginePath $pick.Path }
            elseif (-not $pick.Ok) { $script:Edit = @{ Prompt = "engine folder, file or zip"; Value = ""; Kind = "update-path"; Key = ""; Model = $null } }
        }
        return $true
    }
    # W/A/S/D are navigation, so the source build is F, not S.
    if ($kc -eq "F") {
        $pick = Select-FolderDialog $Root
        if ($pick.Ok -and $pick.Path) { Request-EngineBuild $pick.Path }
        elseif (-not $pick.Ok) { $script:Edit = @{ Prompt = "engine source folder"; Value = ""; Kind = "source-path"; Key = ""; Model = $null } }
        return $true
    }
    if ($kc -eq "O") {
        Open-LabFolder $LabHome
        Toast ("opened " + $LabHome)
        return $true
    }
    if ($kc -eq "M") {
        $script:Edit = @{ Prompt = "old engine or lab folder"; Value = (Split-Path -Parent $Root); Kind = "migrate"; Key = ""; Model = $null }
        return $true
    }
    if ($kc -match '^[1-9]$') {
        $backs = @(Get-EngineBackups)
        $i = [int]$kc - 1
        if ($i -lt $backs.Count) {
            $bk = $backs[$i]
            $path = $bk.FullName
            $label = $bk.Name
            $act = {
                [void](Save-CurrentEngine)
                Copy-Item -LiteralPath $path -Destination $EngineOut -Force
                Set-LabExecutable $EngineOut
                $script:Engine = $EngineOut
                $script:EngineFlagCache = $null
                $script:EngineInfoAt = [datetime]::MinValue
                $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }
                Toast ("restored " + $label + "; every setting kept")
            }.GetNewClosure()
            $script:Confirm = @{ Text = ("restore " + $label + " as the engine? the current engine is saved first; settings stay"); Yes = $act }
        } else {
            Toast "no saved engine to restore"
        }
        return $true
    }
    return $false
}

# ---------------------------------------------------------------------------
# Engine versions. One framed sub-screen lists the engine files this PC holds:
# the active one first, then the newest. It never compiles and never starts
# anything. Activation asks once, deletion asks once, the keep count is one
# number from 1 to 20.
# ---------------------------------------------------------------------------

function Get-EngineKeepValue {
    # The data layer owns the store. A missing or unreadable store shows the
    # default, so the page still draws.
    try { return [int](Get-EngineKeep) } catch { return 5 }
}

function Get-EngineArchName([string]$arch) {
    if (-not $arch) { return "" }
    try {
        $t = Get-EngineArchTable
        if ($t -is [System.Collections.IDictionary]) {
            if ($t.Contains($arch)) { return "$($t[$arch])" }
        } elseif ($t) {
            foreach ($r in @($t)) {
                if ("$(Get-RowField $r 'Arch')" -eq $arch) { return "$(Get-RowField $r 'Name')" }
            }
        }
    } catch { }
    return ""
}

# The arch list as one short word: sm_86, sm_61;89, or arch unknown. Never a
# guess from the file name.
function Get-EngineArchText($list) {
    $parts = @()
    foreach ($a in @($list)) {
        $s = "$a".Trim()
        if ($s) { $parts += $s }
    }
    if ($parts.Count -eq 0) { return "arch unknown" }
    return ("sm_" + ($parts -join ";"))
}

function Get-EngineArchWords($list) {
    $parts = @()
    foreach ($a in @($list)) {
        $s = "$a".Trim()
        if (-not $s) { continue }
        $nm = Get-EngineArchName $s
        if ($nm) { $parts += ($s + " (" + $nm + ")") } else { $parts += $s }
    }
    if ($parts.Count -eq 0) { return "an unknown arch" }
    return ("arch " + ($parts -join ", "))
}

function Get-EngineCardArchText {
    $arch = ""
    try { $arch = "$((Get-SpecsCached).Arch)" } catch { $arch = "" }
    if (-not $arch) { return "this card's arch is unknown" }
    $nm = Get-EngineArchName $arch
    if ($nm) { return ("this card is arch " + $arch + " (" + $nm + ")") }
    return ("this card is arch " + $arch)
}

# runs, no or unknown. The data layer answers runs or yes for a match (two
# spellings exist in the tree); both mean the same thing here. Anything else is
# unknown, never a match.
function Get-EngineRowState($row) {
    $st = ""
    try { $st = "$(Test-EngineRunsHere $row)" } catch { $st = "" }
    if ($st -eq "yes") { $st = "runs" }
    if ($st -ne "runs" -and $st -ne "no" -and $st -ne "unknown") {
        try { $st = "$(Test-ArchOnCard @($row.arch) "$((Get-SpecsCached).Arch)")" } catch { $st = "unknown" }
    }
    if ($st -eq "yes") { $st = "runs" }
    if ($st -ne "runs" -and $st -ne "no") { $st = "unknown" }
    return $st
}

function Get-EngineBuiltTime($row) {
    $out = @{ Ok = $false; D = [datetime]::MinValue; Raw = "$($row.built)" }
    if ($out.Raw) {
        try {
            $out.D = [datetime]::Parse($out.Raw, [Globalization.CultureInfo]::InvariantCulture,
                [Globalization.DateTimeStyles]::AssumeUniversal -bor [Globalization.DateTimeStyles]::AdjustToUniversal)
            $out.Ok = $true
        } catch { }
    }
    if (-not $out.Ok) {
        $f = "$($row.file)"
        if ($f -and (Test-Path -LiteralPath $f)) {
            try { $out.D = (Get-Item -LiteralPath $f).LastWriteTimeUtc; $out.Ok = $true } catch { }
        }
    }
    return $out
}

function Format-EngineMoment($row, [bool]$withYear) {
    $bt = Get-EngineBuiltTime $row
    if (-not $bt.Ok) { return "date unknown" }
    if ($withYear) { return $bt.D.ToString("dd MMM yyyy HH:mm", [Globalization.CultureInfo]::InvariantCulture) }
    return $bt.D.ToString("dd MMM HH:mm", [Globalization.CultureInfo]::InvariantCulture)
}

function Get-EngineRowName($row) {
    $n = "$($row.label)"
    if (-not $n) { $n = "$($row.version)" }
    if (-not $n) {
        $f = "$($row.file)"
        if ($f) { $n = [IO.Path]::GetFileNameWithoutExtension($f) }
    }
    if (-not $n) { $n = "engine" }
    return (One-Line $n)
}

function Format-EngineSize($bytes) {
    $n = 0
    try { $n = [double]$bytes } catch { $n = 0 }
    if ($n -le 0) { return "-" }
    $mb = [math]::Round($n / 1MB, 0)
    return ("$mb MB")
}

function Get-EngineOtherCardText($row) {
    return ("this engine was built for " + (Get-EngineArchWords $row.arch) + "; " + (Get-EngineCardArchText) + "; it may not run")
}

# One row: cursor, number key, active mark, name, arch, date, size, hash and
# the one-word warning. Columns that do not fit are dropped in a fixed order so
# a row never runs over the frame and the name keeps at least six cells.
function Format-EngineRowLine($row, [int]$inner, [int]$index, [bool]$cursor) {
    $state = Get-EngineRowState $row
    $name = Get-EngineRowName $row
    $arch = Get-EngineArchText $row.arch
    $archW = 12
    $bt = Get-EngineBuiltTime $row
    $dateFull = "date unknown"
    $dateShort = ""
    if ($bt.Ok) {
        $dateFull = $bt.D.ToString("dd MMM HH:mm", [Globalization.CultureInfo]::InvariantCulture)
        $dateShort = $bt.D.ToString("ddMMM", [Globalization.CultureInfo]::InvariantCulture)
    }
    $sizeText = Format-EngineSize $row.size
    $hashText = "$($row.sha256)"
    $flag = ""
    if ($state -eq "no") { $flag = "other card" }
    $flagW = 10
    $layouts = @(
        @{ Date = $dateFull; Size = 6; Hash = 8 },
        @{ Date = $dateFull; Size = 6; Hash = 0 },
        @{ Date = $dateShort; Size = 6; Hash = 0 },
        @{ Date = ""; Size = 6; Hash = 0 },
        @{ Date = ""; Size = 0; Hash = 0 }
    )
    $pick = $layouts[$layouts.Count - 1]
    $nameW = 6
    foreach ($v in $layouts) {
        $cost = 4 + 1 + $archW + 1 + $flagW
        if ($v.Date) { $cost += $v.Date.Length + 1 }
        if ($v.Size -gt 0) { $cost += $v.Size + 1 }
        if ($v.Hash -gt 0) { $cost += $v.Hash + 1 }
        $room = $inner - $cost
        if ($room -ge 10) { $pick = $v; $nameW = $room; break }
        if ($room -ge 6 -and $room -gt $nameW) { $pick = $v; $nameW = $room }
    }
    if ($nameW -gt 34) { $nameW = 34 }
    $nameS = Trunc-End $name $nameW
    $key = " "
    if ($index -ge 0 -and $index -lt 9) { $key = [string]($index + 1) }
    $plain = " "
    if ($cursor) { $plain = ">" }
    $plain += $key
    if ($row.active) { $plain += "*" } else { $plain += " " }
    $plain += " " + (PadT $nameS $nameW) + " " + (PadT $arch $archW) + " "
    if ($pick.Date) { $plain += (PadT $pick.Date $pick.Date.Length) + " " }
    if ($pick.Size -gt 0) { $plain += (PadL $sizeText $pick.Size) + " " }
    if ($pick.Hash -gt 0) {
        $hashS = $hashText
        if ($hashS.Length -gt $pick.Hash) { $hashS = $hashS.Substring(0, $pick.Hash) }
        $plain += (PadT $hashS $pick.Hash) + " "
    }
    $plain += (PadT $flag $flagW)
    if ($cursor) { return (Row-Sel $plain $inner) }
    $line = " " + (Mute $key)
    if ($row.active) { $line += (C $script:Accent "*") } else { $line += " " }
    $line += " " + (C $script:Text (PadT $nameS $nameW)) + " " + (Mute (PadT $arch $archW)) + " "
    if ($pick.Date) { $line += (C $script:Dim (PadT $pick.Date $pick.Date.Length)) + " " }
    if ($pick.Size -gt 0) { $line += (Mute (PadL $sizeText $pick.Size)) + " " }
    if ($pick.Hash -gt 0) {
        $hashS = $hashText
        if ($hashS.Length -gt $pick.Hash) { $hashS = $hashS.Substring(0, $pick.Hash) }
        $line += (C $script:Dim (PadT $hashS $pick.Hash)) + " "
    }
    if ($flag) { $line += (C $script:Warn (PadT $flag $flagW)) } else { $line += (" " * $flagW) }
    return $line
}

function Open-EngineList {
    $script:EngineListBack = $script:Tab
    $script:EngineSel = 0
    $script:EnginePick = $true
}

function Close-EngineList {
    $script:EnginePick = $false
}

function Screen-EngineList($lay) {
    $rows = @(Get-EngineRows)
    $n = $rows.Count
    if ($script:EngineSel -ge $n) { $script:EngineSel = [Math]::Max(0, $n - 1) }
    if ($script:EngineSel -lt 0) { $script:EngineSel = 0 }
    $inner = $lay.Inner
    $keepN = Get-EngineKeepValue
    $body = New-Object System.Collections.ArrayList
    [void]$body.Add((Pad ((C $script:Accent "*") + (Mute " active") + (Mute "   keeps the newest ") +
        (C $script:Text "$keepN") + (Mute "   ") + (KC "k") + (Mute " keep"))))
    [void]$body.Add("")
    if ($n -eq 0) {
        [void]$body.Add((Pad (C $script:Text "No engine is recorded yet.")))
        [void]$body.Add((Pad (Mute "Build the engine, or press U to update it.")))
        while ($body.Count -lt $lay.Body) { [void]$body.Add("") }
        return @{ Body = @($body); Hint = (Get-ScreenHints "EngineList" $inner); Title = "Engine versions" }
    }
    $room = $lay.Body - 4
    if ($room -lt 1) { $room = 1 }
    if ($n -gt $room) { $room = [Math]::Max(1, $room - 1) }
    $first = Win-Start $script:EngineSel $room $n
    $last = [Math]::Min($n, $first + $room)
    for ($i = $first; $i -lt $last; $i++) {
        [void]$body.Add((Format-EngineRowLine $rows[$i] $inner $i ($i -eq $script:EngineSel)))
    }
    if ($n -gt $room) { [void]$body.Add((Pad (Mute (Win-Label $first $room $n)))) }
    while ($body.Count -lt ($lay.Body - 1)) { [void]$body.Add("") }
    $sel = $rows[$script:EngineSel]
    $st = Get-EngineRowState $sel
    $note = [IO.Path]::GetFileName("$($sel.file)")
    $col = $script:Dim
    if ($st -eq "no") { $note = Get-EngineOtherCardText $sel; $col = $script:Warn }
    elseif ($st -eq "unknown") { $note = "arch unknown; " + (Get-EngineCardArchText); $col = $script:Warn }
    if (-not $note) { $note = Get-EngineRowName $sel }
    [void]$body.Add((Pad (C $col (Trunc-End (One-Line $note) ($inner - $script:Gutter)))))
    if ($body.Count -gt $lay.Body) { $body.RemoveRange($lay.Body, $body.Count - $lay.Body) }
    return @{ Body = @($body); Hint = (Get-ScreenHints "EngineList" $inner); Title = "Engine versions" }
}

function Request-ActivateEngineRow($row) {
    if (-not $row) { return }
    if ($row.active) { Toast "that engine is active already"; return }
    $state = Get-EngineRowState $row
    $ver = "$($row.version)"
    if (-not $ver) { $ver = "version unknown" }
    $text = "activate engine " + $ver + ", built " + (Format-EngineMoment $row $true) + ", " +
        (Get-EngineArchWords $row.arch) + "? the lab saves the active engine first; nothing is compiled"
    if ($state -eq "no") {
        $text = (Get-EngineOtherCardText $row) + "; " + $text
    } elseif ($state -eq "unknown") {
        $text = "the arch of this engine is unknown; " + (Get-EngineCardArchText) + "; " + $text
    }
    $r = $row
    $act = { Activate-EngineRow $r }.GetNewClosure()
    $script:Confirm = @{ Text = $text; Yes = $act }
}

# Copy one engine file into the installed path. The file the user chose is
# read only: it is hashed, copied to a temporary file beside the installed
# engine, and that copy is hashed again. Nothing replaces the installed engine
# until both hashes agree.
#
# The swap itself is two renames on one volume: the installed engine is
# renamed to the backup folder's dated name, then the verified copy is renamed
# into place. If the second rename fails the first is undone, so the installed
# engine keeps its bytes and its engines.json row. The dated name, the row and
# the keep count are the existing backup path; only the way the old file moves
# (rename, not copy) is new, because a copy cannot be undone.
function Copy-EngineToInstalled([string]$src, [string]$out, [string]$want) {
    $res = @{ Ok = $false; Reason = ""; Backup = ""; Hash = "" }
    if (-not $src -or -not (Test-Path -LiteralPath $src -PathType Leaf)) { $res.Reason = "the chosen engine file is gone"; return $res }
    if (-not $out) { $res.Reason = "the lab does not know where the installed engine goes"; return $res }
    # 1. The chosen file's own hash, before any write.
    $srcHash = ""
    try { $srcHash = (Get-FileHash -LiteralPath $src -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant() }
    catch { $res.Reason = "the chosen engine could not be read: " + (One-Line $_.Exception.Message); return $res }
    if (-not $srcHash) { $res.Reason = "the chosen engine could not be hashed"; return $res }
    if ($want -and $want.Length -ge 16) {
        $prefix = $want.ToLowerInvariant()
        if ($prefix.Length -gt 16) { $prefix = $prefix.Substring(0, 16) }
        if (-not $srcHash.StartsWith($prefix)) {
            $res.Reason = "the chosen file does not match the hash saved for that version"
            return $res
        }
    }
    # 2. A copy beside the installed engine, on the same volume, so the last
    # step is a rename and never a cross-volume move.
    $dir = Split-Path -Parent $out
    if ($dir -and -not (Test-Path -LiteralPath $dir)) {
        try { New-Item -ItemType Directory -Path $dir -Force -ErrorAction Stop | Out-Null }
        catch { $res.Reason = "the engine folder could not be created: " + (One-Line $_.Exception.Message); return $res }
    }
    $tmp = $out + ".incoming"
    if (Test-Path -LiteralPath $tmp) { try { Remove-Item -LiteralPath $tmp -Force -ErrorAction Stop } catch { } }
    try { Copy-Item -LiteralPath $src -Destination $tmp -Force -ErrorAction Stop }
    catch {
        try { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue } catch { }
        $res.Reason = "the chosen engine could not be copied: " + (One-Line $_.Exception.Message)
        return $res
    }
    # 3. The copy must match the source's hash byte for byte.
    $tmpHash = ""
    try { $tmpHash = (Get-FileHash -LiteralPath $tmp -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant() } catch { $tmpHash = "" }
    if (-not $tmpHash -or $tmpHash -ne $srcHash) {
        try { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue } catch { }
        $res.Reason = "the copy does not match the chosen engine's hash"
        return $res
    }
    # 4. The swap. Nothing from here on can lose the installed engine: its
    # bytes only ever move to a name beside it, never off the disk.
    $bak = ""
    if (Test-Path -LiteralPath $out -PathType Leaf) {
        $at = Get-Date
        for ($i = 0; $i -lt 60; $i++) {
            $cand = Join-Path $dir ("hyper-" + $at.AddMinutes($i).ToString("yyyy-MM-dd-HHmm") + $script:ExeSuffix)
            if (-not (Test-Path -LiteralPath $cand)) { $bak = $cand; break }
        }
        if (-not $bak) { $bak = Join-Path $dir ("hyper-" + $at.ToString("yyyy-MM-dd-HHmm") + $script:ExeSuffix) }
        try { Move-Item -LiteralPath $out -Destination $bak -ErrorAction Stop }
        catch {
            $bak = ""
            try { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue } catch { }
            $res.Reason = "the installed engine is in use and could not be set aside: " + (One-Line $_.Exception.Message)
            return $res
        }
    }
    try { Move-Item -LiteralPath $tmp -Destination $out -ErrorAction Stop; Set-LabExecutable $out }
    catch {
        if ($bak) { try { Move-Item -LiteralPath $bak -Destination $out -Force -ErrorAction Stop } catch { } }
        $bak = ""
        try { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue } catch { }
        $res.Reason = "the verified copy could not be put in place: " + (One-Line $_.Exception.Message)
        return $res
    }
    $res.Ok = $true
    $res.Hash = $srcHash
    $res.Backup = $bak
    return $res
}

# Put one engine row in place: copy the chosen file into the installed path,
# then mark that row active. No compile, ever. The chosen file is never moved,
# never deleted and never written; a failure leaves it, the installed engine
# and the engines.json rows exactly as they were, and the toast names why.
function Activate-EngineRow($row) {
    if (-not $row) { return }
    $src = "$($row.file)"
    $out = "$EngineOut"
    if (-not $out) { $out = "$script:Engine" }
    if (-not $src -or -not (Test-Path -LiteralPath $src -PathType Leaf)) { Toast "that engine file is gone"; return }
    if (-not $out) { Toast "the lab does not know where the installed engine goes"; return }
    $srcPath = ""
    $outPath = ""
    try { $srcPath = (Resolve-Path -LiteralPath $src -ErrorAction Stop).Path } catch { $srcPath = [IO.Path]::GetFullPath($src) }
    try { $outPath = (Resolve-Path -LiteralPath $out -ErrorAction Stop).Path } catch { $outPath = [IO.Path]::GetFullPath($out) }
    if ([string]::Equals($srcPath, $outPath, [StringComparison]::OrdinalIgnoreCase)) {
        Toast "that file is the installed engine; the lab will not copy a file onto itself"
        return
    }
    $res = $null
    try { $res = Copy-EngineToInstalled $srcPath $outPath "$($row.sha256)" } catch {
        $res = @{ Ok = $false; Reason = "the copy stopped: " + (One-Line $_.Exception.Message); Backup = "" }
    }
    if (-not $res -or -not $res.Ok) {
        $why = "the reason is unknown"
        if ($res -and $res.Reason) { $why = "$($res.Reason)" }
        Toast ("engine not activated: " + $why + "; the chosen file is untouched")
        Write-EngineInstallNote ("activate refused: " + $why + "; source " + $srcPath)
        return
    }
    $saved = "$($res.Backup)"
    if ($saved) {
        try { [void](Add-EngineRow $saved "rollback" @() "") } catch { }
        try { [void](Prune-EngineRows) } catch { }
    }
    # The new row owns the installed path; a row that pointed at the old
    # installed file now points at the dated backup (or is gone), so it is
    # dropped. No row keeps a stale active flag.
    try {
        $st = Read-EnginesState
        $outKey = $out.ToLowerInvariant()
        $next = @()
        foreach ($r in @(Get-EngineStateList $st)) {
            if ("$(Get-RowField $r 'id')" -eq "$($row.id)") {
                Set-RowField $r "file" $out
                Set-RowField $r "active" $true
                Set-RowField $r "source" "rollback"
                $next += $r
                continue
            }
            if ("$(Get-RowField $r 'file')".ToLowerInvariant() -eq $outKey) { continue }
            Set-RowField $r "active" $false
            $next += $r
        }
        Set-EngineStateList $st $next
        Save-EnginesState $st
    } catch { }
    $script:Engine = $out
    $script:EngineFlagCache = $null
    $script:EngineInfoAt = [datetime]::MinValue
    $script:ServerCache = @{ At = [datetime]::MinValue; Info = $null }
    $ver = "$($row.version)"
    if (-not $ver) { $ver = "version unknown" }
    Toast ("engine " + $ver + " is active; " + (Get-EngineArchText @($row.arch)))
}

function Get-EngineStateList($st) {
    if (-not $st) { return @() }
    if ($st -is [System.Collections.IDictionary]) {
        foreach ($n in @("Engines", "engines")) { if ($st.Contains($n)) { return @($st[$n]) } }
        return @()
    }
    foreach ($n in @("engines", "Engines")) {
        if ($st.PSObject.Properties[$n]) { return @($st.$n) }
    }
    return @()
}

function Set-EngineStateList($st, $list) {
    if (-not $st) { return }
    if ($st -is [System.Collections.IDictionary]) {
        foreach ($n in @("Engines", "engines")) { if ($st.Contains($n)) { $st[$n] = @($list); return } }
        return
    }
    foreach ($n in @("engines", "Engines")) {
        if ($st.PSObject.Properties[$n]) { $st.$n = @($list); return }
    }
}

function Remove-EngineListRow($row) {
    if (-not $row) { return }
    $f = "$($row.file)"
    $leaf = [IO.Path]::GetFileName($f)
    if ($f) {
        if (-not (Test-Path -LiteralPath $f)) { Toast ("that file is gone: " + $leaf); return }
        try { Remove-Item -LiteralPath $f -Force -ErrorAction Stop } catch {
            Toast ("the file was not deleted: " + (One-Line $_.Exception.Message))
            return
        }
    }
    try {
        $st = Read-EnginesState
        $list = @(Get-EngineStateList $st)
        $id = "$($row.id)"
        $kept = @($list | Where-Object { "$(Get-RowField $_ 'id')" -ne $id })
        Set-EngineStateList $st $kept
        Save-EnginesState $st
    } catch {
        Toast ("the engine was deleted, but its record was not: " + (One-Line $_.Exception.Message))
        return
    }
    if ($leaf) { Toast ("deleted " + $leaf) } else { Toast "engine deleted" }
}

function Request-DeleteEngineRow($row) {
    if (-not $row) { return }
    if ($row.active) { Toast "this is the active engine; activate another one first"; return }
    $leaf = [IO.Path]::GetFileName("$($row.file)")
    if (-not $leaf) { $leaf = Get-EngineRowName $row }
    $text = "delete " + $leaf + ", built " + (Format-EngineMoment $row $true) + ", " +
        (Format-EngineSize $row.size) + "? this cannot be undone"
    $r = $row
    $act = { Remove-EngineListRow $r }.GetNewClosure()
    $script:Confirm = @{ Text = $text; Yes = $act }
}

function Open-EngineKeepInput {
    $n = Get-EngineKeepValue
    $script:Edit = @{ Prompt = "engines to keep (1-20)"; Value = "$n"; Kind = "engine-keep"; Key = ""; Model = $null; Fresh = $true }
}

function Set-EngineKeepFromInput([string]$text) {
    $n = 0
    if (-not [int]::TryParse("$text".Trim(), [ref]$n) -or $n -lt 1 -or $n -gt 20) {
        Toast "use a number from 1 to 20"
        return
    }
    try { Set-EngineKeep $n } catch { Toast "the keep count was not saved" }
}

function Handle-EngineListKey($k) {
    $kn = $k.Key.ToString()
    $kc = Get-KeyChar $k
    $rows = @(Get-EngineRows)
    $n = $rows.Count
    if ($script:EngineSel -ge $n) { $script:EngineSel = [Math]::Max(0, $n - 1) }
    if ($script:EngineSel -lt 0) { $script:EngineSel = 0 }
    if ($kn -eq "Escape" -or $kn -eq "Backspace") { Close-EngineList; return $true }
    $page = [Math]::Max(1, $script:Lay.Body - 5)
    if ($kn -eq "UpArrow" -or $kc -eq "W") { if ($script:EngineSel -gt 0) { $script:EngineSel-- }; return $true }
    if ($kn -eq "DownArrow" -or $kc -eq "S") { if ($script:EngineSel -lt ($n - 1)) { $script:EngineSel++ }; return $true }
    if ($kn -eq "PageUp") { $script:EngineSel = [Math]::Max(0, $script:EngineSel - $page); return $true }
    if ($kn -eq "PageDown") { $script:EngineSel = [Math]::Min([Math]::Max(0, $n - 1), $script:EngineSel + $page); return $true }
    if ($kn -eq "Home") { $script:EngineSel = 0; return $true }
    if ($kn -eq "End") { $script:EngineSel = [Math]::Max(0, $n - 1); return $true }
    if ($kn -eq "Enter") { if ($n -gt 0) { Request-ActivateEngineRow $rows[$script:EngineSel] }; return $true }
    if ($kn -eq "Delete") { if ($n -gt 0) { Request-DeleteEngineRow $rows[$script:EngineSel] }; return $true }
    if ($kc -eq "K") { Open-EngineKeepInput; return $true }
    if ($kc -match '^[1-9]$') {
        $i = [int]$kc - 1
        if ($i -lt $n) { Request-ActivateEngineRow $rows[$i] }
        return $true
    }
    return $false
}
